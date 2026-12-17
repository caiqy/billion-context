import { baseIdOf } from "./prune.js";
import { refToIndex } from "./refs.js";
import { coveredMessageIds } from "./state.js";
import type { CompressionBlock, CompressionState, CoreMessage } from "./types.js";

// deriveMessageId mints "h_" + 16 lowercase hex, optionally with a within-pass
// cluster suffix "_<n>" and/or a sub-id projection "#<tail>". These are the only
// ids that collide across turns; reserved ids (acp_summary_*, retrieved_*, host
// ids) never do and are left untouched.
const CONTENT_HASH_ROOT = /^h_([0-9a-f]{16})(?:_\d+)?(?:#.*)?$/;

// In-memory idempotency markers for arrays/messages already projected onto a
// specific remintBindings snapshot. Never serialized or exposed on the wire.
const RESOLVED_ARRAY_SIG = new WeakMap<readonly CoreMessage[], string>();
const RESOLVED_MESSAGE_SIG = new WeakMap<CoreMessage, string>();

function clusterRoot(id: string): string | null {
  const m = CONTENT_HASH_ROOT.exec(id);
  return m ? `h_${m[1]}` : null;
}

/** Shared root-family predicate (P2-2): returns true iff `source` and `target`
 *  belong to the exact same content-hash cluster root (or identical non-hash
 *  base), rejecting malformed cross-root bindings like `A -> B`. */
export function isSameRemintRoot(source: string, target: string): boolean {
  const sb = baseIdOf(source);
  const tb = baseIdOf(target);
  const sr = clusterRoot(sb);
  const tr = clusterRoot(tb);
  if (sr !== null || tr !== null) return sr !== null && sr === tr;
  return sb === tb;
}

/** Enumerate ALL established remint target base IDs (P1-2 / R6-04): covers BOTH
 *  primary `state.remintBindings` targets (`A_1`) AND all secondary
 *  `state.remintMultiBindings` targets (`A_2`, `A_3`, ...), so fold-reconcile
 *  and downstream consumers never let `repair` claim any reminted instance. */
export function collectRemintTargets(
  state: Pick<CompressionState, "remintBindings" | "remintMultiBindings">,
): ReadonlySet<string> {
  const targets = new Set<string>();
  if (state.remintBindings) {
    for (const target of Object.values(state.remintBindings)) {
      if (typeof target === "string" && target.length > 0) {
        targets.add(baseIdOf(target));
      }
    }
  }
  if (state.remintMultiBindings) {
    for (const list of Object.values(state.remintMultiBindings)) {
      if (!Array.isArray(list)) continue;
      for (const target of list) {
        if (typeof target === "string" && target.length > 0) {
          targets.add(baseIdOf(target));
        }
      }
    }
  }
  return targets;
}

function bindingsSignature(
  bindings: Record<string, string>,
  multiBindings?: Record<string, string[]>,
): string {
  const keys = Object.keys(bindings);
  if (keys.length === 0) return "";
  keys.sort();
  let out = "";
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]!;
    if (i > 0) out += ";";
    out += `${k}=${bindings[k]!}`;
  }
  if (multiBindings) {
    const mKeys = Object.keys(multiBindings);
    if (mKeys.length > 0) {
      mKeys.sort();
      out += "|";
      for (let i = 0; i < mKeys.length; i++) {
        const k = mKeys[i]!;
        if (i > 0) out += ";";
        out += `${k}=[${multiBindings[k]!.join(",")}]`;
      }
    }
  }
  return out;
}

function markResolvedProjection(
  messages: CoreMessage[],
  bindings: Record<string, string> | undefined,
  touchedIndices?: ReadonlySet<number>,
  multiBindings?: Record<string, string[]>,
): void {
  if (!bindings) return;
  const sig = bindingsSignature(bindings, multiBindings);
  if (sig.length === 0) return;
  RESOLVED_ARRAY_SIG.set(messages, sig);
  if (touchedIndices) {
    for (const idx of touchedIndices) {
      const m = messages[idx];
      if (m) RESOLVED_MESSAGE_SIG.set(m, sig);
    }
  }
}

function reasoningCompanionWillBePruned(
  messages: CoreMessage[],
  index: number,
  coveredBases: Set<string>,
  prior: Set<string>,
): boolean {
  let j = index;
  while (
    j + 1 < messages.length &&
    messages[j + 1]!.contentType === "reasoning"
  ) {
    j++;
  }
  const companion = messages[j + 1];
  if (
    companion === undefined ||
    companion.role !== "assistant" ||
    (companion.contentType !== "text" && companion.contentType !== "tool-call")
  ) {
    return true;
  }
  if (!coveredBases.has(baseIdOf(companion.id))) return false;
  return prior.has(companion.id) || clusterRoot(companion.id) === null;
}

export interface RemintResult {
  messages: CoreMessage[];
  bindings: Record<string, string> | undefined;
  multiBindings?: Record<string, string[]> | undefined;
  provenance?: Record<string, string> | undefined;
}

interface LogicalInstance {
  rawBase: string;
  indices: number[];
  tails: string[];
  seenTails: Set<string>;
  lastIdx: number;
}

/** Shared per-occurrence partitioning (P1-B / P1-C): groups multi-part siblings
 *  (both `A#0`/`A#1` and un-suffixed head `A` + `A#p1`) into ONE LogicalInstance,
 *  starting a fresh LogicalInstance whenever a tail repeats or a bare head
 *  appears after a gap. Used identically by `applyRemintBindings` and
 *  `remintCoveredLiveIdsWithBindings`. */
function partitionLogicalInstances(
  messages: readonly CoreMessage[],
  idxs: readonly number[],
): LogicalInstance[] {
  const instances: LogicalInstance[] = [];
  const openByRawBase = new Map<string, LogicalInstance>();
  for (const i of idxs) {
    const id = messages[i]!.id;
    const rawBase = baseIdOf(id);
    const hash = id.indexOf("#");
    const tail = hash > 0 ? id.slice(hash) : "";
    const existing = openByRawBase.get(rawBase);
    const startsNewInstance =
      existing === undefined ||
      existing.seenTails.has(tail) ||
      (tail === "" && existing.lastIdx !== i - 1);
    if (startsNewInstance) {
      const inst: LogicalInstance = {
        rawBase,
        indices: [i],
        tails: [tail],
        seenTails: new Set([tail]),
        lastIdx: i,
      };
      instances.push(inst);
      openByRawBase.set(rawBase, inst);
    } else {
      existing.indices.push(i);
      existing.tails.push(tail);
      existing.seenTails.add(tail);
      existing.lastIdx = i;
    }
  }
  return instances;
}

/** Count logical occurrences per `rawBase` in an ordered ID sequence (such as
 *  `state.lastPassIds`) using the exact same grouping rule as
 *  `partitionLogicalInstances` (P1-3 / R6-05): ensures asymmetric multipart
 *  occurrences (`[A]` vs `[A, A#p1]`) consume one whole logical prior instance
 *  instead of leaving a dangling `#p1` count that swallows a fresh duplicate. */
function countLogicalInstancesByBase(ids: readonly string[]): Map<string, number> {
  const counts = new Map<string, number>();
  const openByRawBase = new Map<string, { seenTails: Set<string>; lastIdx: number }>();
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i]!;
    const rawBase = baseIdOf(id);
    const hash = id.indexOf("#");
    const tail = hash > 0 ? id.slice(hash) : "";
    const existing = openByRawBase.get(rawBase);
    const startsNewInstance =
      existing === undefined ||
      existing.seenTails.has(tail) ||
      (tail === "" && existing.lastIdx !== i - 1);
    if (startsNewInstance) {
      counts.set(rawBase, (counts.get(rawBase) ?? 0) + 1);
      openByRawBase.set(rawBase, { seenTails: new Set([tail]), lastIdx: i });
    } else {
      existing.seenTails.add(tail);
      existing.lastIdx = i;
    }
  }
  return counts;
}

function isProvenanceVerified(
  prov: Record<string, string> | undefined,
  rawBase: string,
  targetBase: string,
): boolean {
  return prov?.[rawBase] === `v:${targetBase}`;
}

function isProvenanceAttested(
  prov: Record<string, string> | undefined,
  rawBase: string,
  targetBase: string,
): boolean {
  const entry = prov?.[rawBase];
  return entry === `v:${targetBase}` || entry === `a:${targetBase}`;
}

function bindingSlotOrder(base: string, root: string): number {
  if (base === root) return 0;
  if (base.startsWith(`${root}_`)) {
    const n = Number(base.slice(root.length + 1));
    if (Number.isInteger(n) && n > 0) return n;
  }
  return Number.MAX_SAFE_INTEGER;
}

interface BindingMovability {
  /** Keys that can shift read-only without minting a new target (`applyRemintBindings`). */
  movable: Set<string>;
  /** Keys whose upstream chain origin is missing or pinned (`structuredClone([A_1])`
   *  under `{ A: A_1, A_1: A_2 }`) — already-projected subsets that MUST stay seated. */
  chainOriginBlocked: Set<string>;
  /** Keys blocked by a WeakMap-pinned target (`[raw A, pinned A_1]`) — MUST stay seated. */
  pinBlocked: Set<string>;
}

/** Determine which rawBase keys in `bindings` can safely advance to their
 *  targetBase without colliding with an already-seated or pinned target in
 *  `presentBases` (P1-A / P1-B / P2-C: shared between `applyRemintBindings`
 *  and `remintCoveredLiveIdsWithBindings`, with O(N) path-compressed memoization). */
function analyzeBindingMovability(
  bindings: Record<string, string>,
  presentBases: ReadonlySet<string>,
  pinnedBases: ReadonlySet<string> = new Set(),
): BindingMovability {
  const byRoot = new Map<string, Array<[string, string]>>();
  for (const [rawBase, targetBase] of Object.entries(bindings)) {
    if (targetBase === rawBase) continue;
    const root = clusterRoot(rawBase) ?? rawBase;
    const list = byRoot.get(root);
    if (list) list.push([rawBase, targetBase]);
    else byRoot.set(root, [[rawBase, targetBase]]);
  }
  const movable = new Set<string>();
  const chainOriginBlocked = new Set<string>();
  const pinBlocked = new Set<string>();
  for (const [root, list] of byRoot) {
    // P1-3: if a binding key `rawBase` is ALSO the target of an earlier link in
    // the same root chain (`prev -> rawBase -> targetBase`), it may only shift
    // when its entire upstream chain origin is present and unpinned in this
    // array. That prevents already-projected cloned subsets like
    // `structuredClone([A_1])` under `{ A: A_1, A_1: A_2 }` from drifting to
    // `A_2` when `A` is absent.
    const sourceOfTarget = new Map<string, string>();
    for (const [rawBase, targetBase] of list) {
      sourceOfTarget.set(targetBase, rawBase);
    }
    // P2-C: path-compressed memoization keeps upstream chain-origin checks O(N)
    // even on 4,000-link single-root binding chains (previously O(N^2) ~908ms).
    const originMemo = new Map<string, boolean>();
    const chainOriginPresent = (rawBase: string): boolean => {
      const cached = originMemo.get(rawBase);
      if (cached !== undefined) return cached;
      const path: string[] = [];
      const visited = new Set<string>();
      let cur = rawBase;
      let ok = true;
      while (sourceOfTarget.has(cur)) {
        const memoHit = originMemo.get(cur);
        if (memoHit !== undefined) {
          ok = memoHit;
          break;
        }
        if (visited.has(cur)) break;
        visited.add(cur);
        path.push(cur);
        const prev = sourceOfTarget.get(cur)!;
        if (!presentBases.has(prev) || pinnedBases.has(prev)) {
          ok = false;
          break;
        }
        cur = prev;
      }
      for (const node of path) originMemo.set(node, ok);
      originMemo.set(rawBase, ok);
      return ok;
    };
    list.sort(
      (a, b) => bindingSlotOrder(b[0], root) - bindingSlotOrder(a[0], root),
    );
    for (const [rawBase, targetBase] of list) {
      if (!presentBases.has(rawBase)) continue;
      if (pinnedBases.has(rawBase)) continue;
      if (pinnedBases.has(targetBase) || pinBlocked.has(targetBase)) {
        pinBlocked.add(rawBase);
        continue;
      }
      if (!chainOriginPresent(rawBase)) {
        chainOriginBlocked.add(rawBase);
        continue;
      }
      if (!presentBases.has(targetBase) || movable.has(targetBase)) {
        movable.add(rawBase);
      }
    }
  }
  return { movable, chainOriginBlocked, pinBlocked };
}

function computeMovableBindingKeys(
  bindings: Record<string, string>,
  presentBases: ReadonlySet<string>,
  pinnedBases: ReadonlySet<string> = new Set(),
): Set<string> {
  return analyzeBindingMovability(bindings, presentBases, pinnedBases).movable;
}

interface LogicalPoint {
  startIdx: number;
  endIdx: number;
  indices: number[];
  pos: number;
  base: string;
}

/** Unified O(N log N) strictly order-preserving chain finder across ALL block
 *  sizes (P1-D: eliminates the 512/513 DP-vs-LIS discontinuity).
 *
 *  Splits matched points only when >2 genuinely UNKNOWN messages sit between
 *  adjacent matched points (known historical refs / prior / covered messages
 *  never break continuity), then runs strict LIS on block position within each
 *  compact segment. Ties prefer earlier `startIdx`. */
function findBestOrderedChain(
  pts: LogicalPoint[],
  unknownBetween: (lo: number, hi: number) => number,
): LogicalPoint[] {
  const n = pts.length;
  if (n === 0) return [];
  if (n === 1) return [pts[0]!];

  let bestChain: LogicalPoint[] = [];
  let segStart = 0;
  for (let i = 1; i <= n; i++) {
    const split =
      i === n ||
      unknownBetween(pts[i - 1]!.endIdx + 1, pts[i]!.startIdx) > 2;
    if (!split) continue;
    const seg = pts.slice(segStart, i);
    segStart = i;
    const tails: number[] = [];
    const prev = new Int32Array(seg.length).fill(-1);
    for (let j = 0; j < seg.length; j++) {
      const pos = seg[j]!.pos;
      let lo = 0;
      let hi = tails.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (seg[tails[mid]!]!.pos < pos) lo = mid + 1;
        else hi = mid;
      }
      if (lo > 0) prev[j] = tails[lo - 1]!;
      tails[lo] = j;
    }
    if (tails.length > bestChain.length) {
      const chain: LogicalPoint[] = [];
      for (let cur = tails[tails.length - 1]!; cur !== -1; cur = prev[cur]!) {
        chain.push(seg[cur]!);
      }
      chain.reverse();
      bestChain = chain;
    }
  }
  return bestChain;
}

interface EchoAnalysis {
  /** Indices proven to be historical echoes (skip fresh Pass B reminting). */
  echoedIndices: Set<number>;
  /** Subset of `echoedIndices` backed by strong non-tail, prefix-anchored
   *  proof sufficient to self-heal a stale/polluted Pass A binding (P0-A / P1-C).
   *  Never includes cold-restart live targets or trailing user turns. */
  selfHealIndices: Set<number>;
}

/** Order-preserving, timeline-anchored historical echo detector (P0-A / P1-1 / P1-C / P1-D).
 *
 *  Separates two distinct decisions:
 *  1. `echoedIndices`: indices proven to echo a folded block (prevents Pass B
 *     from freshly reminting folded history after a short interleaved turn).
 *  2. `selfHealIndices`: strictly stronger subset eligible to revoke an
 *     already-established Pass A binding when recovering a polluted session
 *     (including inactive polluted blocks under P1-C, while NEVER revoking
 *     legitimate cold-restart bindings whose targets exist in the live ledger). */
function collectHistoricalEchoIndices(
  messages: CoreMessage[],
  state: CompressionState,
  prior: ReadonlySet<string>,
  hasPriorPass: boolean,
  coveredBases: ReadonlySet<string>,
): EchoAnalysis {
  const n = messages.length;
  const echoed = new Set<number>();
  const selfHeal = new Set<number>();
  if (n === 0 || state.blocks.length === 0) {
    return { echoedIndices: echoed, selfHealIndices: selfHeal };
  }

  const refSeqByRaw = new Map<string, number>();
  const refSeqByBase = new Map<string, number>();
  for (const [rawId, ref] of Object.entries(state.messageRefs.byRaw)) {
    const seq = refToIndex(ref);
    if (seq === null) continue;
    refSeqByRaw.set(rawId, seq);
    const b = baseIdOf(rawId);
    const prev = refSeqByBase.get(b);
    if (prev === undefined || seq < prev) refSeqByBase.set(b, seq);
  }

  const incomingBases = new Array<string>(n);
  const incomingRefSeq = new Array<number | null>(n);
  const incomingByBase = new Map<string, number[]>();
  const refAnchorIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    const id = messages[i]!.id;
    const b = baseIdOf(id);
    incomingBases[i] = b;
    const r = refSeqByRaw.get(id) ?? refSeqByBase.get(b) ?? null;
    incomingRefSeq[i] = r;
    if (r !== null) refAnchorIndices.push(i);
    const list = incomingByBase.get(b);
    if (list) list.push(i);
    else incomingByBase.set(b, [i]);
  }

  const prevBindings = state.remintBindings;
  const allCandidateCoveredBases = new Set<string>();

  interface BlockDescriptor {
    block: CompressionBlock;
    isPollutedInactive: boolean;
    seq: string[];
    posByBase: Map<string, number>;
    minRef: number | null;
    maxRef: number | null;
  }

  const descriptors: BlockDescriptor[] = [];
  for (const block of state.blocks) {
    // P1-4: expanded or retired blocks (including active=true, retired=true
    // blocks that carry no summary in the model view) must NEVER participate
    // in echo suppression or binding self-healing.
    if (block.expanded === true || block.retired === true) continue;

    let isPollutedInactive = false;
    if (!block.active) {
      // P1-C / R6-03: allow inactive non-expanded/non-retired blocks with
      // established `prevBindings` into historical echo detection (both warm
      // and cold) so restored original prefixes before a naturally-seated
      // duplicate tail (`[original, b1..., done, before, dup_1...]`) are
      // recognized as echoes. Actual binding revocation STILL requires
      // `hasPriorPass` AND positive per-point `provenPollutedPoints`.
      if (!prevBindings) {
        continue;
      }
      const uniqueInactive = new Set<string>();
      for (const id of block.effectiveMessageIds) uniqueInactive.add(baseIdOf(id));
      if (uniqueInactive.size < 3) continue;
      let pollutedHits = 0;
      let alreadyActiveCovered = 0;
      for (const b of uniqueInactive) {
        if (coveredBases.has(b)) alreadyActiveCovered++;
        const bound = prevBindings[b];
        if (
          typeof bound === "string" &&
          bound !== b &&
          !coveredBases.has(bound)
        ) {
          pollutedHits++;
        }
      }
      if (alreadyActiveCovered * 2 >= uniqueInactive.size) continue;
      if (pollutedHits < 3 || pollutedHits * 2 < uniqueInactive.size) continue;
      isPollutedInactive = true;
    }

    const seq: string[] = [];
    const posByBase = new Map<string, number>();
    let minRef: number | null = null;
    let maxRef: number | null = null;
    for (const id of block.effectiveMessageIds) {
      const b = baseIdOf(id);
      allCandidateCoveredBases.add(b);
      if (!posByBase.has(b)) {
        posByBase.set(b, seq.length);
        seq.push(b);
      }
      const r = refSeqByRaw.get(id) ?? refSeqByBase.get(b) ?? null;
      if (r !== null) {
        if (minRef === null || r < minRef) minRef = r;
        if (maxRef === null || r > maxRef) maxRef = r;
      }
    }
    // R6-02: fall back to the block's persisted birth ref/seq coordinates when
    // folded bare IDs are no longer present in `messageRefs.byRaw` (e.g. after
    // cold SQLite egress reload of deactivated blocks).
    if (maxRef === null) {
      const endRefSeq =
        typeof block.endRef === "string" ? refToIndex(block.endRef) : null;
      if (endRefSeq !== null) {
        maxRef = endRefSeq;
      } else if (
        typeof block.endSeq === "number" &&
        Number.isInteger(block.endSeq) &&
        block.endSeq >= 1
      ) {
        maxRef = block.endSeq;
      }
    }
    if (minRef === null) {
      const startRefSeq =
        typeof block.startRef === "string" ? refToIndex(block.startRef) : null;
      if (startRefSeq !== null) {
        minRef = startRefSeq;
      } else if (
        typeof block.startSeq === "number" &&
        Number.isInteger(block.startSeq) &&
        block.startSeq >= 1
      ) {
        minRef = block.startSeq;
      }
    }
    if (seq.length > 0) {
      descriptors.push({
        block,
        isPollutedInactive,
        seq,
        posByBase,
        minRef,
        maxRef,
      });
    }
  }
  if (descriptors.length === 0) {
    return { echoedIndices: echoed, selfHealIndices: selfHeal };
  }

  // P2-6 / P2-1 / P2-C: precompute one base `alwaysUnknownPrefix` plus a
  // sparse sorted list of ref-bearing non-covered/non-prior indices so even
  // hundreds of blocks with distinct `maxRef` thresholds stay bounded in memory
  // (at most 32 cached Int32Arrays; beyond that, exact binary search over the
  // sparse list).
  const alwaysUnknownPrefix = new Int32Array(n + 1);
  const sparseUnknownRefIdxs: number[] = [];
  const sparseUnknownRefSeqs: number[] = [];
  for (let i = 0; i < n; i++) {
    const baseKnown =
      allCandidateCoveredBases.has(incomingBases[i]!) ||
      prior.has(messages[i]!.id);
    const ri = incomingRefSeq[i];
    if (baseKnown) {
      alwaysUnknownPrefix[i + 1] = alwaysUnknownPrefix[i]!;
    } else if (ri === null || ri === undefined) {
      alwaysUnknownPrefix[i + 1] = alwaysUnknownPrefix[i]! + 1;
    } else {
      alwaysUnknownPrefix[i + 1] = alwaysUnknownPrefix[i]!;
      sparseUnknownRefIdxs.push(i);
      sparseUnknownRefSeqs.push(ri);
    }
  }
  const UNKNOWN_PREFIX_CACHE_CAP = 32;
  const unknownPrefixCache = new Map<number | null, Int32Array>();
  const getUnknownBetween = (
    maxRef: number | null,
  ): ((lo: number, hi: number) => number) => {
    if (maxRef === null || sparseUnknownRefIdxs.length === 0) {
      return (lo, hi) => alwaysUnknownPrefix[hi]! - alwaysUnknownPrefix[lo]!;
    }
    let cached = unknownPrefixCache.get(maxRef);
    if (cached === undefined && unknownPrefixCache.size < UNKNOWN_PREFIX_CACHE_CAP) {
      cached = new Int32Array(alwaysUnknownPrefix);
      let extra = 0;
      let sp = 0;
      for (let i = 0; i < n; i++) {
        if (sp < sparseUnknownRefIdxs.length && sparseUnknownRefIdxs[sp] === i) {
          if (sparseUnknownRefSeqs[sp]! > maxRef) extra++;
          sp++;
        }
        cached[i + 1] = cached[i + 1]! + extra;
      }
      unknownPrefixCache.set(maxRef, cached);
    }
    if (cached !== undefined) {
      const prefix = cached;
      return (lo, hi) => prefix[hi]! - prefix[lo]!;
    }
    return (lo, hi) => {
      let count = alwaysUnknownPrefix[hi]! - alwaysUnknownPrefix[lo]!;
      let l = 0;
      let r = sparseUnknownRefIdxs.length;
      while (l < r) {
        const mid = (l + r) >>> 1;
        if (sparseUnknownRefIdxs[mid]! < lo) l = mid + 1;
        else r = mid;
      }
      for (let p = l; p < sparseUnknownRefIdxs.length && sparseUnknownRefIdxs[p]! < hi; p++) {
        if (sparseUnknownRefSeqs[p]! > maxRef) count++;
      }
      return count;
    };
  };

  const analyzeBlock = (desc: BlockDescriptor, minDistinctHits: number) => {
    const { seq, posByBase, maxRef } = desc;
    // Fast O(|block|) hit-count pre-filter via inverted index.
    let distinctHitBases = 0;
    const rawMatchedIndices: number[] = [];
    for (let s = 0; s < seq.length; s++) {
      const hits = incomingByBase.get(seq[s]!);
      if (!hits) continue;
      distinctHitBases++;
      for (let h = 0; h < hits.length; h++) rawMatchedIndices.push(hits[h]!);
    }
    if (distinctHitBases < minDistinctHits) return null;

    // Timeline upper bound: nothing AFTER the first non-block message with a
    // strictly newer ref sequence can be a historical echo of this block.
    let windowEnd = n - 1;
    if (maxRef !== null) {
      for (let a = 0; a < refAnchorIndices.length; a++) {
        const i = refAnchorIndices[a]!;
        if (posByBase.has(incomingBases[i]!)) continue;
        const r = incomingRefSeq[i]!;
        if (r > maxRef) {
          windowEnd = i - 1;
          break;
        }
      }
    }
    if (windowEnd < 0) return null;

    rawMatchedIndices.sort((a, b) => a - b);
    const pts: LogicalPoint[] = [];
    for (let k = 0; k < rawMatchedIndices.length; k++) {
      const i = rawMatchedIndices[k]!;
      if (i > windowEnd) break;
      const base = incomingBases[i]!;
      const pos = posByBase.get(base)!;
      const last = pts.length > 0 ? pts[pts.length - 1]! : undefined;
      if (last && last.base === base && last.endIdx === i - 1) {
        last.endIdx = i;
        last.indices.push(i);
      } else {
        pts.push({ startIdx: i, endIdx: i, indices: [i], pos, base });
      }
    }
    if (pts.length < minDistinctHits) return null;

    const unknownBetween = getUnknownBetween(maxRef);
    const chain = findBestOrderedChain(pts, unknownBetween);
    if (chain.length < minDistinctHits) return null;
    const firstIdx = chain[0]!.startIdx;
    const lastIdx = chain[chain.length - 1]!.endIdx;
    let totalIndicesInChain = 0;
    for (const pt of chain) totalIndicesInChain += pt.indices.length;

    const earlierBasesBeforeChain = new Set<string>();
    for (let j = 0; j < firstIdx; j++) {
      earlierBasesBeforeChain.add(incomingBases[j]!);
    }

    let minLaterRefAfterChain: number | null = null;
    let minPriorLaterRefAfterChain: number | null = null;
    const minAnchorFloor = maxRef !== null ? maxRef : 1;
    for (let a = refAnchorIndices.length - 1; a >= 0; a--) {
      const j = refAnchorIndices[a]!;
      if (j <= lastIdx) break;
      const baseJ = incomingBases[j]!;
      if (posByBase.has(baseJ) || allCandidateCoveredBases.has(baseJ)) continue;
      const rj = incomingRefSeq[j]!;
      if (rj > minAnchorFloor) {
        if (maxRef !== null && (minLaterRefAfterChain === null || rj < minLaterRefAfterChain)) {
          minLaterRefAfterChain = rj;
        }
        // P0-B / R6-02: for destructive double-mint self-healing, the trailing
        // anchor MUST have already existed in `state.lastPassIds` (`prior`) and
        // NOT be a repeated echo of an earlier pre-chain message (`done`/`before`).
        if (
          prior.has(messages[j]!.id) &&
          !earlierBasesBeforeChain.has(baseJ) &&
          (minPriorLaterRefAfterChain === null || rj < minPriorLaterRefAfterChain)
        ) {
          minPriorLaterRefAfterChain = rj;
        }
      }
    }
    const hasLaterRefAnchor = minLaterRefAfterChain !== null;

    // P0-A / P1-1 / P1-2: when firstIdx === 1, index 0 MUST itself be a proven
    // historical anchor (`prior`, covered block, or ref <= maxRef). Never allow
    // a single common previously-seen reply (`done`, `ok`) after an unknown
    // opening prompt to vouch for a historical prefix echo.
    let hasEarlierOrPrefixPosition = false;
    if (firstIdx === 0) {
      hasEarlierOrPrefixPosition = true;
    } else if (firstIdx === 1) {
      const r0 = incomingRefSeq[0];
      const knownIndex0 =
        prior.has(messages[0]!.id) ||
        allCandidateCoveredBases.has(incomingBases[0]!) ||
        (r0 !== null && r0 !== undefined && (maxRef === null || r0 <= maxRef));
      hasEarlierOrPrefixPosition = knownIndex0;
    } else {
      for (let j = 0; j < firstIdx; j++) {
        const rj = incomingRefSeq[j];
        if (
          echoed.has(j) ||
          prior.has(messages[j]!.id) ||
          allCandidateCoveredBases.has(incomingBases[j]!) ||
          (rj !== null && rj !== undefined && (maxRef === null || rj <= maxRef))
        ) {
          hasEarlierOrPrefixPosition = true;
          break;
        }
      }
    }

    // P0-1 / P0-B / R6-01 / R6-02: explicit POSITIVE pollution authorization
    // (`provenPollutedPoints`) with four-state disposition:
    // - "verified": `prevProvenance[base] === "v:<bound>"` -> NEVER polluted.
    // - "dormant": `br === null` (e.g. legacy `a:` binding whose target aged
    //   out of a short view across reload) -> ZERO pollution proof, NEVER revoke!
    // - "legacy-unknown": missing double-mint timeline proof or shielded by an
    //   earlier external live anchor (`minExternalPreRef < br`) -> NEVER revoke!
    // - "proven-polluted": unverified binding with a live `br` strictly newer
    //   than a confirmed prior post-chain tail anchor (`minAnchorFloor < r_tail < br`)
    //   and no shielding pre-chain external anchor -> authorized to self-heal.
    const provenPollutedPoints = new Set<number>();
    const prevProvenance = state.remintProvenance;
    if (prevBindings) {
      let anchorPtr = 0;
      let minExternalPreRef: number | null = null;
      for (let c = 0; c < chain.length; c++) {
        const pt = chain[c]!;
        while (
          anchorPtr < refAnchorIndices.length &&
          refAnchorIndices[anchorPtr]! < pt.startIdx
        ) {
          const j = refAnchorIndices[anchorPtr]!;
          anchorPtr++;
          const rj = incomingRefSeq[j]!;
          if (j === 0 && rj <= 1) continue;
          if (posByBase.has(incomingBases[j]!) || allCandidateCoveredBases.has(incomingBases[j]!)) {
            continue;
          }
          if (echoed.has(j)) continue;
          if (minExternalPreRef === null || rj < minExternalPreRef) {
            minExternalPreRef = rj;
          }
        }
        const bound = prevBindings[pt.base];
        if (typeof bound !== "string" || bound === pt.base) continue;
        // Disposition "verified": never retroactively revoke proven-clean births.
        if (isProvenanceVerified(prevProvenance, pt.base, bound)) {
          continue;
        }
        // Disposition "dormant" / "legacy-unknown": absent live ref means zero
        // timeline evidence of double-minting — NEVER treat missing ref as pollution
        // when the binding is attested dormant (`a:`) OR the ledger carries live refs.
        // Only an un-rebuilt unattested legacy fixture with an empty ref ledger
        // whose polluted target appeared in `prior` (`lastPassIds`) may self-heal.
        const br = refSeqByBase.get(bound) ?? null;
        if (br === null) {
          if (
            refSeqByBase.size === 0 &&
            !isProvenanceAttested(prevProvenance, pt.base, bound) &&
            prior.has(bound)
          ) {
            provenPollutedPoints.add(c);
          }
          continue;
        }
        const hasDoubleMintTimelineProof =
          minPriorLaterRefAfterChain !== null &&
          minPriorLaterRefAfterChain < br &&
          (maxRef === null || minPriorLaterRefAfterChain > maxRef);
        if (!hasDoubleMintTimelineProof) continue;
        if (minExternalPreRef !== null && minExternalPreRef < br) continue;
        // Disposition "proven-polluted": positive authorization to self-heal.
        provenPollutedPoints.add(c);
      }
    }

    return {
      chain,
      firstIdx,
      lastIdx,
      totalIndicesInChain,
      hasEarlierOrPrefixPosition,
      hasLaterRefAnchor,
      unknownBeforeFirst: unknownBetween(0, firstIdx),
      unknownInsideChain: unknownBetween(firstIdx, lastIdx + 1),
      provenPollutedPoints,
    };
  };

  const confirmedSpans: Array<{ firstIdx: number; lastIdx: number }> = [];

  // Pass 1: medium & large blocks (unique base count >= 3).
  for (const desc of descriptors) {
    const m = desc.seq.length;
    if (m < 3) continue;
    const fit = analyzeBlock(desc, 3);
    if (!fit) continue;
    const matched = fit.chain.length;
    if (matched < 3) continue;
    if (!fit.hasEarlierOrPrefixPosition) continue;

    // P0-A: NEVER silently swallow a trailing user prompt at the end of the
    // request! A tail-reaching match is only accepted for non-user prefix
    // rewinds with ZERO unknown messages before `firstIdx`.
    const reachesTail = fit.lastIdx === n - 1;
    if (reachesTail) {
      if (messages[n - 1]!.role === "user") continue;
      if (fit.firstIdx > 1 || fit.unknownBeforeFirst > 0 || matched * 2 < m) {
        continue;
      }
    }

    const majorityMatch = matched * 2 >= m;
    const posSpan = fit.chain[matched - 1]!.pos - fit.chain[0]!.pos + 1;
    const truncatedLargeSlice =
      m >= 6 && matched >= 4 && !reachesTail && posSpan <= matched * 2;

    if (majorityMatch || truncatedLargeSlice) {
      const eligibleForSelfHeal =
        hasPriorPass && !reachesTail && majorityMatch;
      for (let c = 0; c < fit.chain.length; c++) {
        const pt = fit.chain[c]!;
        const allowPointSelfHeal =
          eligibleForSelfHeal && fit.provenPollutedPoints.has(c);
        for (const idx of pt.indices) {
          echoed.add(idx);
          if (allowPointSelfHeal) selfHeal.add(idx);
        }
      }
      confirmedSpans.push({ firstIdx: fit.firstIdx, lastIdx: fit.lastIdx });
    }
  }

  // Pass 2: small blocks (1–2 unique bases, active only). Require 100% compact
  // contiguous match, never touching the trailing end of the request, AND
  // strong timeline or adjacent-confirmed-block proof.
  for (const desc of descriptors) {
    if (desc.isPollutedInactive) continue;
    const m = desc.seq.length;
    if (m >= 3) continue;
    const fit = analyzeBlock(desc, m);
    if (!fit) continue;
    const matched = fit.chain.length;
    if (matched !== m) continue;
    if (fit.lastIdx >= n - 1) continue;
    if (fit.unknownInsideChain > 0) continue;
    if (fit.lastIdx - fit.firstIdx + 1 > fit.totalIndicesInChain + 1) continue;

    const hasConfirmedLaterBlock =
      fit.hasEarlierOrPrefixPosition &&
      confirmedSpans.some((span) => span.firstIdx > fit.lastIdx);
    if (!fit.hasLaterRefAnchor && !hasConfirmedLaterBlock) continue;

    const eligibleForSelfHeal =
      hasPriorPass && (fit.hasLaterRefAnchor || hasConfirmedLaterBlock);
    for (let c = 0; c < fit.chain.length; c++) {
      const pt = fit.chain[c]!;
      const allowPointSelfHeal =
        eligibleForSelfHeal && fit.provenPollutedPoints.has(c);
      for (const idx of pt.indices) {
        echoed.add(idx);
        if (allowPointSelfHeal) selfHeal.add(idx);
      }
    }
    confirmedSpans.push({ firstIdx: fit.firstIdx, lastIdx: fit.lastIdx });
  }

  return { echoedIndices: echoed, selfHealIndices: selfHeal };
}

/** Idempotent projection of pre-remint message arrays onto the post-remint id
 *  space recorded in `state.remintBindings` (#6057 / P1-A).
 *
 *  Guarantees:
 *  1. WeakMap signature tracking: any array or message instance already
 *     produced for the same binding snapshot stays pinned and blocks upstream
 *     keys from colliding onto its slot (preventing `[A_1, A_1]` duplicates).
 *  2. Same-turn duplicate separation: when the exact same covered raw id
 *     appears multiple times (historical prefix echo + trailing duplicate),
 *     only the trailing duplicate is projected so prefix echo and live copy
 *     keep distinct ids.
 *  3. Slot-ordered collision safety on freshly cloned arrays. */
export function applyRemintBindings(
  messages: CoreMessage[],
  state: CompressionState,
): CoreMessage[] {
  const bindings = state.remintBindings;
  const multiBindings = state.remintMultiBindings;
  if (!bindings) return messages;
  const sig = bindingsSignature(bindings, multiBindings);
  if (sig.length === 0) return messages;
  if (RESOLVED_ARRAY_SIG.get(messages) === sig) return messages;

  const presentBases = new Set<string>();
  const pinnedBases = new Set<string>();
  const idxsByRawBase = new Map<string, number[]>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    const b = baseIdOf(m.id);
    presentBases.add(b);
    if (RESOLVED_MESSAGE_SIG.get(m) === sig) {
      pinnedBases.add(b);
    }
    const list = idxsByRawBase.get(b);
    if (list) list.push(i);
    else idxsByRawBase.set(b, [i]);
  }

  const movable = computeMovableBindingKeys(bindings, presentBases, pinnedBases);

  // P1-B / P1-C / P1-3 (R6-06): resolve BOTH single-target AND multi-target
  // projections strictly per `LogicalInstance` (using `partitionLogicalInstances`),
  // eliminating per-full-id `#pN` divergence between `applyRemintBindings` and
  // `remintCoveredLiveIdsWithBindings`.
  const targetByIndex = new Map<number, string>();
  for (const [rb, idxs] of idxsByRawBase) {
    const primaryTarget = bindings[rb];
    if (!primaryTarget || primaryTarget === rb) continue;
    const multiTargets = multiBindings?.[rb];
    const hasMulti = Array.isArray(multiTargets) && multiTargets.length >= 2;
    if (!hasMulti && !movable.has(rb)) continue;

    const unpinnedInsts = partitionLogicalInstances(messages, idxs).filter(
      (inst) => !inst.indices.some((idx) => RESOLVED_MESSAGE_SIG.get(messages[idx]!) === sig),
    );
    if (unpinnedInsts.length === 0) continue;

    if (hasMulti) {
      // P1-3C: filter out targets already seated by a non-moving or pinned
      // instance (e.g. cloned `A_2` in `[U, A_2, A, A, X]` under `A -> [A_1, A_2, A_3]`)
      // so seated targets stay in place while remaining occurrences claim the
      // open slots (`[U, A_2, A_1, A_3, X]`), matching `processTurn` 1:1.
      const availableTargets = multiTargets.filter(
        (t) =>
          t !== rb &&
          !pinnedBases.has(t) &&
          (!presentBases.has(t) || movable.has(t)),
      );
      if (availableTargets.length === 0) continue;
      const assignCount = Math.min(unpinnedInsts.length, availableTargets.length);
      const startInst = unpinnedInsts.length - assignCount;
      for (let k = 0; k < assignCount; k++) {
        const inst = unpinnedInsts[startInst + k]!;
        const target = availableTargets[k]!;
        for (const idx of inst.indices) {
          targetByIndex.set(idx, target);
        }
      }
    } else {
      // Single-target binding: keep earlier historical prefix occurrences (with
      // ALL of their `#pN` parts!) bare, and project ONLY the trailing
      // unpinned `LogicalInstance` onto `primaryTarget`.
      const trailing = unpinnedInsts[unpinnedInsts.length - 1]!;
      for (const idx of trailing.indices) {
        targetByIndex.set(idx, primaryTarget);
      }
    }
  }

  // Track occupied full ids among non-moving messages to guarantee zero
  // duplicate full ids introduced by projection (P1-A / P1-3 invariant).
  const finalOccupiedFullIds = new Set<string>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    if (!targetByIndex.has(i)) {
      finalOccupiedFullIds.add(m.id);
    }
  }

  let changed = false;
  const touched = new Set<number>();
  const out = messages.map((m, idx) => {
    const targetBase = targetByIndex.get(idx);
    if (targetBase === undefined) return m;
    const hash = m.id.indexOf("#");
    const tail = hash > 0 ? m.id.slice(hash) : "";
    const projectedId = `${targetBase}${tail}`;
    if (finalOccupiedFullIds.has(projectedId)) {
      return m;
    }
    finalOccupiedFullIds.add(projectedId);
    changed = true;
    touched.add(idx);
    return { ...m, id: projectedId };
  });
  if (!changed) return messages;
  markResolvedProjection(out, bindings, touched, multiBindings);
  return out;
}

export function remintCoveredLiveIdsWithBindings(
  messages: CoreMessage[],
  state: CompressionState,
): RemintResult {
  const coveredBases = new Set<string>();
  for (const id of coveredMessageIds(state)) coveredBases.add(baseIdOf(id));
  const inactiveBases = new Set<string>();
  for (const block of state.blocks) {
    if (block.active) continue;
    for (const id of block.effectiveMessageIds) {
      inactiveBases.add(baseIdOf(id));
    }
  }
  const prevBindings = state.remintBindings;
  const prevMultiBindings = state.remintMultiBindings;
  const prevProvenance = state.remintProvenance;
  const prevSig = prevBindings
    ? bindingsSignature(prevBindings, prevMultiBindings)
    : "";
  const hasAnyPrevBinding = prevSig.length > 0;
  if (coveredBases.size === 0 && inactiveBases.size === 0 && !hasAnyPrevBinding) {
    return { messages, bindings: undefined, multiBindings: undefined, provenance: undefined };
  }

  // Idempotency guard (P1-A): if the caller fed an already-resolved view from
  // this exact binding snapshot back into processTurn, return it verbatim.
  if (hasAnyPrevBinding && RESOLVED_ARRAY_SIG.get(messages) === prevSig) {
    return {
      messages,
      bindings: prevBindings,
      multiBindings: prevMultiBindings,
      provenance: prevProvenance,
    };
  }

  const hasPriorPass = state.lastPassIds !== undefined;
  const hasColdLedgerRefs =
    !hasPriorPass &&
    coveredBases.size > 0 &&
    Object.keys(state.messageRefs.byRaw).length > 0;
  if (!hasPriorPass && !hasAnyPrevBinding && !hasColdLedgerRefs) {
    return { messages, bindings: undefined, multiBindings: undefined, provenance: undefined };
  }
  const prior = new Set(state.lastPassIds ?? []);
  const priorInstanceCountsByBase = countLogicalInstancesByBase(
    state.lastPassIds ?? [],
  );
  const priorBases = new Set((state.lastPassIds ?? []).map(baseIdOf));
  const { echoedIndices, selfHealIndices } = collectHistoricalEchoIndices(
    messages,
    state,
    prior,
    hasPriorPass,
    coveredBases,
  );

  // P0-3 / P0-2 / P2-1: on cold restart (`lastPassIds === undefined`) when the
  // session was restored with live `messageRefs.byRaw`, precompute per-block
  // external live-ref anchor positions in O(N + |blocks|) so per-message
  // disambiguation runs in O(1) (no O(N^2) block-base copying on large blocks).
  // Recognizes both j >= 1 non-block anchors AND a truncated post-opening live
  // anchor moved to index 0 (`ref > maxRef` when maxRef is known, or `ref > 1`
  // past the opening pin m00001 when maxRef is null).
  let coldLedgerAllowsMint: ((idx: number, rawBase: string) => boolean) | null =
    null;
  if (hasColdLedgerRefs) {
    const refSeqByRaw = new Map<string, number>();
    const refSeqByBase = new Map<string, number>();
    for (const [rawId, ref] of Object.entries(state.messageRefs.byRaw)) {
      const seq = refToIndex(ref);
      if (seq === null) continue;
      refSeqByRaw.set(rawId, seq);
      const b = baseIdOf(rawId);
      const prev = refSeqByBase.get(b);
      if (prev === undefined || seq < prev) refSeqByBase.set(b, seq);
    }
    const liveRefPositions: Array<{ idx: number; base: string; ref: number }> = [];
    let lastLiveRefIdx = -1;
    let lastLiveRefSeq = -1;
    for (let i = 0; i < messages.length; i++) {
      const id = messages[i]!.id;
      const b = baseIdOf(id);
      const r = refSeqByRaw.get(id) ?? refSeqByBase.get(b) ?? null;
      if (r !== null) {
        liveRefPositions.push({ idx: i, base: b, ref: r });
        lastLiveRefIdx = i;
        lastLiveRefSeq = r;
      }
    }
    const hasTrustedTrailingAnchor =
      lastLiveRefIdx >= 1 || (lastLiveRefIdx === 0 && lastLiveRefSeq > 1);

    interface ColdBlockMeta {
      id: number;
      bases: Set<string>;
      maxRef: number | null;
      firstExternalAnchorIdx: number;
    }
    const computeFirstExternalAnchor = (
      bases: ReadonlySet<string>,
      maxRef: number | null,
    ): number => {
      for (let p = 0; p < liveRefPositions.length; p++) {
        const entry = liveRefPositions[p]!;
        if (bases.has(entry.base)) continue;
        const validAnchor =
          entry.idx >= 1
            ? maxRef === null || entry.ref > maxRef
            : maxRef !== null
              ? entry.ref > maxRef
              : entry.ref > 1;
        if (validAnchor) return entry.idx;
      }
      return -1;
    };

    const coveringBlocksByBase = new Map<string, ColdBlockMeta[]>();
    let blockMetaSeq = 0;
    for (const block of state.blocks) {
      if (!block.active || block.expanded === true || block.retired === true) {
        continue;
      }
      const bases = new Set<string>();
      let maxRef: number | null = null;
      for (const id of block.effectiveMessageIds) {
        const b = baseIdOf(id);
        bases.add(b);
        const r = refSeqByRaw.get(id) ?? refSeqByBase.get(b) ?? null;
        if (r !== null && (maxRef === null || r > maxRef)) maxRef = r;
      }
      const entry: ColdBlockMeta = {
        id: blockMetaSeq++,
        bases,
        maxRef,
        firstExternalAnchorIdx: computeFirstExternalAnchor(bases, maxRef),
      };
      for (const b of bases) {
        const list = coveringBlocksByBase.get(b);
        if (list) list.push(entry);
        else coveringBlocksByBase.set(b, [entry]);
      }
    }
    const multiBlockCache = new Map<
      string,
      { maxRef: number | null; firstExternalAnchorIdx: number }
    >();
    coldLedgerAllowsMint = (idx: number, rawBase: string): boolean => {
      const blocks = coveringBlocksByBase.get(rawBase);
      if (!blocks || blocks.length === 0) return false;
      let coverMaxRef: number | null;
      let firstExtIdx: number;
      if (blocks.length === 1) {
        coverMaxRef = blocks[0]!.maxRef;
        firstExtIdx = blocks[0]!.firstExternalAnchorIdx;
      } else {
        const key = blocks.map((b) => b.id).join(",");
        let cached = multiBlockCache.get(key);
        if (cached === undefined) {
          const unionBases = new Set<string>();
          let maxRef: number | null = null;
          for (const b of blocks) {
            for (const base of b.bases) unionBases.add(base);
            if (b.maxRef !== null && (maxRef === null || b.maxRef > maxRef)) {
              maxRef = b.maxRef;
            }
          }
          cached = {
            maxRef,
            firstExternalAnchorIdx: computeFirstExternalAnchor(unionBases, maxRef),
          };
          multiBlockCache.set(key, cached);
        }
        coverMaxRef = cached.maxRef;
        firstExtIdx = cached.firstExternalAnchorIdx;
      }
      if (firstExtIdx === -1 || idx <= firstExtIdx) return false;
      if (coverMaxRef !== null) return true;
      return hasTrustedTrailingAnchor && idx > lastLiveRefIdx;
    };
  }

  const presentBases = new Set<string>();
  const pinnedBases = new Set<string>();
  for (const m of messages) {
    const b = baseIdOf(m.id);
    presentBases.add(b);
    if (hasAnyPrevBinding && RESOLVED_MESSAGE_SIG.get(m) === prevSig) {
      pinnedBases.add(b);
    }
  }
  // P1-B: share the EXACT same chain-origin & pin-blocking contract with
  // `applyRemintBindings` so cloned subsets (`structuredClone([A_1])`) and
  // mixed `[raw A, pinned A_1]` resolve identically across `applyRemintBindings`
  // and `processTurn`, while genuinely new unpinned identical messages (e.g.
  // Turn 2 `[U, A, A_1]` under `{ A: A_1 }`) still displace cleanly and mint
  // only the new instance in Pass B.
  const passAMovability =
    prevBindings !== undefined
      ? analyzeBindingMovability(prevBindings, presentBases, pinnedBases)
      : {
          movable: new Set<string>(),
          chainOriginBlocked: new Set<string>(),
          pinBlocked: new Set<string>(),
        };
  const passASeatedBlocked = new Set<string>([
    ...passAMovability.chainOriginBlocked,
    ...passAMovability.pinBlocked,
  ]);

  const groups = new Map<string, number[]>();
  for (let i = 0; i < messages.length; i++) {
    const root = clusterRoot(messages[i]!.id);
    if (root === null) continue;
    const idxs = groups.get(root);
    if (idxs) idxs.push(i);
    else groups.set(root, [i]);
  }

  const prevBindingsByRoot = new Map<string, Array<[string, string]>>();
  if (prevBindings) {
    for (const [rawBase, targetBase] of Object.entries(prevBindings)) {
      const root = clusterRoot(rawBase);
      if (root === null) continue;
      const list = prevBindingsByRoot.get(root);
      if (list) list.push([rawBase, targetBase]);
      else prevBindingsByRoot.set(root, [[rawBase, targetBase]]);
    }
    for (const [root, list] of prevBindingsByRoot) {
      list.sort(
        (a, b) => bindingSlotOrder(a[0], root) - bindingSlotOrder(b[0], root),
      );
    }
  }

  const next = [...messages];
  const nextBindings: Record<string, string> = {};
  const nextMultiBindings: Record<string, string[]> = {};
  const nextProvenance: Record<string, string> = {};
  const revokedRawBases = new Set<string>();
  const deferredSeatedKeys = new Set<string>();
  const touchedIndices = new Set<number>();
  let changed = false;

  for (const [root, idxs] of groups) {
    const prevGroupBindings = prevBindingsByRoot.get(root);
    const conflict = idxs.some(
      (i) =>
        coveredBases.has(baseIdOf(messages[i]!.id)) ||
        inactiveBases.has(baseIdOf(messages[i]!.id)),
    );
    if (!conflict && !prevGroupBindings) continue;

    const boundIndices = new Set<number>();
    const usedTargets = new Set<string>();
    const usedFullIds = new Set<string>();

    // P1-3 / P1-4 / P1-B / P1-C: shared per-occurrence partitioning.
    const instances = partitionLogicalInstances(messages, idxs);
    const instanceCountByRawBase = new Map<string, number>();
    const lastInstanceIdxByRawBase = new Map<string, number>();
    for (let u = 0; u < instances.length; u++) {
      const rb = instances[u]!.rawBase;
      instanceCountByRawBase.set(rb, (instanceCountByRawBase.get(rb) ?? 0) + 1);
      lastInstanceIdxByRawBase.set(rb, u);
    }
    const assignedTargetsByRawBase = new Map<string, string[]>();
    const recordAssignedTarget = (
      rawBase: string,
      targetBase: string,
      verified: boolean,
    ): void => {
      const list = assignedTargetsByRawBase.get(rawBase);
      if (list) list.push(targetBase);
      else assignedTargetsByRawBase.set(rawBase, [targetBase]);
      if (nextBindings[rawBase] === undefined) {
        nextBindings[rawBase] = targetBase;
        nextProvenance[rawBase] = verified
          ? `v:${targetBase}`
          : `a:${targetBase}`;
      }
    };

    // Pass A (#8135 / P0-A / P1-A / P1-B / P1-C): deterministically replay
    // established remint bindings per logical occurrence instance.
    if (prevGroupBindings && prevGroupBindings.length > 0) {
      const prevKeys = new Set<string>(prevGroupBindings.map((entry) => entry[0]));
      const prevTargets = prevGroupBindings.map((entry) => entry[1]);
      const prevTargetSet = new Set<string>(prevTargets);
      if (prevMultiBindings) {
        for (const [rb] of prevGroupBindings) {
          for (const mt of prevMultiBindings[rb] ?? []) {
            prevTargetSet.add(mt);
          }
        }
      }
      const distinctRawBases: string[] = [];
      const distinctRawBaseSet = new Set<string>();
      for (const i of idxs) {
        const rb = baseIdOf(messages[i]!.id);
        if (!distinctRawBaseSet.has(rb)) {
          distinctRawBaseSet.add(rb);
          distinctRawBases.push(rb);
        }
      }

      const hasPureRawKey = distinctRawBases.some(
        (rb) => prevKeys.has(rb) && !prevTargetSet.has(rb),
      );
      const hasSeatedTerminalTarget = distinctRawBases.some(
        (rb) => prevTargetSet.has(rb) && !prevKeys.has(rb),
      );
      const clusterAlreadyProjected =
        !hasPureRawKey &&
        hasSeatedTerminalTarget &&
        distinctRawBases.every((rb) => prevTargetSet.has(rb));

      if (clusterAlreadyProjected) {
        for (const i of idxs) {
          const id = messages[i]!.id;
          boundIndices.add(i);
          usedTargets.add(baseIdOf(id));
          usedFullIds.add(id);
        }
        for (const [rb, tb] of prevGroupBindings) {
          if (nextBindings[rb] === undefined) nextBindings[rb] = tb;
          // P1-1A: NEVER promote an unverified legacy binding to `"v:"` solely
          // because `hasPriorPass` is true — only Pass B birth minting confers
          // `"v:"` verified provenance; replay preserves existing tier verbatim.
          nextProvenance[rb] = isProvenanceVerified(prevProvenance, rb, tb)
            ? `v:${tb}`
            : `a:${tb}`;
          const multi = prevMultiBindings?.[rb];
          if (multi && multi.length >= 2) {
            nextMultiBindings[rb] = [...multi];
          }
        }
      } else {
        let alignedTargetByRawBase: Map<string, string> | null = null;
        if (distinctRawBases.length < prevTargets.length) {
          const headCovered = coveredBases.has(prevTargets[0]!);
          const tailLive = !coveredBases.has(prevTargets[prevTargets.length - 1]!);
          if (headCovered && tailLive) {
            const tailTargets = prevTargets.slice(
              prevTargets.length - distinctRawBases.length,
            );
            const alreadySeated = distinctRawBases.every(
              (rb, k) => rb === tailTargets[k],
            );
            if (!alreadySeated) {
              alignedTargetByRawBase = new Map();
              for (let k = 0; k < distinctRawBases.length; k++) {
                alignedTargetByRawBase.set(distinctRawBases[k]!, tailTargets[k]!);
              }
            }
          }
        }

        const resolvePassATarget = (rawBase: string): string | undefined => {
          if (alignedTargetByRawBase !== null) {
            return alignedTargetByRawBase.get(rawBase);
          }
          if (
            prevBindings &&
            Object.prototype.hasOwnProperty.call(prevBindings, rawBase)
          ) {
            return prevBindings[rawBase];
          }
          return undefined;
        };

        // P1-2: pre-pin already-resolved WeakMap instances in this cluster
        // BEFORE Pass A assigns any binding, so mixed `[raw A, pinned A_1]`
        // NEVER moves `raw A` onto `A_1` and produces duplicate `[A_1, A_1]`.
        if (hasAnyPrevBinding) {
          for (const inst of instances) {
            if (
              inst.indices.some(
                (idx) => RESOLVED_MESSAGE_SIG.get(messages[idx]!) === prevSig,
              )
            ) {
              for (const idx of inst.indices) {
                boundIndices.add(idx);
                usedTargets.add(baseIdOf(messages[idx]!.id));
                usedFullIds.add(messages[idx]!.id);
              }
            }
          }
        }

        // P1-B: when not running head-covered tail alignment, honor the shared
        // `chainOriginBlocked` and `pinBlocked` guards from
        // `analyzeBindingMovability`:
        // - Cloned subsets (`structuredClone([A_1])` under `{ A: A_1, A_1: A_2 }`)
        //   where upstream `A` is absent stay seated in place (`[A_1]`) and MUST
        //   NOT drift to `[A_2]` in Pass A or Pass B.
        // - Mixed `[raw A, pinned A_1]` where `A_1` is WeakMap-pinned keeps
        //   `raw A` seated (`[A, A_1]`) instead of minting `[A_2, A_1]`.
        // - Genuinely new unpinned identical arrivals (`[U, A, A_1]` under
        //   `{ A: A_1 }`, or `[U, A, A_1, A_2]` under `{ A: A_1, A_1: A_2 }`)
        //   are NOT blocked here: Pass A binds the established keys and Pass B
        //   mints ONLY the displaced trailing new instance (`A_2` / `A_3`).
        if (alignedTargetByRawBase === null) {
          for (const inst of instances) {
            if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
            const rb = inst.rawBase;
            if (prevKeys.has(rb) && passASeatedBlocked.has(rb)) {
              for (const idx of inst.indices) {
                boundIndices.add(idx);
                usedTargets.add(baseIdOf(messages[idx]!.id));
                usedFullIds.add(messages[idx]!.id);
              }
              deferredSeatedKeys.add(rb);
            }
          }
        }

        // R6-03 (P1-1B): when an echoed historical original (covered by an
        // active or deactivated block) is restored in the SAME turn alongside a
        // strictly later non-echoed instance ALREADY seated at its established
        // `targetBase` (e.g. Google wire naturally assigning `_1` to the
        // trailing legitimate duplicate `[original, b1..., done, before, dup_1...]`),
        // keep the echoed original bare so the old block stays/reactivates active
        // and let the trailing duplicate keep `targetBase` without pushing to `_2`.
        if (alignedTargetByRawBase === null) {
          for (let u = 0; u < instances.length; u++) {
            const inst = instances[u]!;
            if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
            const rawBase = inst.rawBase;
            if (!coveredBases.has(rawBase) && !inactiveBases.has(rawBase)) continue;
            if (!inst.indices.some((idx) => echoedIndices.has(idx))) continue;
            const targetBase = resolvePassATarget(rawBase);
            if (
              targetBase === undefined ||
              targetBase === rawBase ||
              coveredBases.has(targetBase)
            ) {
              continue;
            }
            let seatedDupIdx = -1;
            for (let u2 = u + 1; u2 < instances.length; u2++) {
              const cand = instances[u2]!;
              if (cand.rawBase !== targetBase) continue;
              if (cand.indices.some((idx) => boundIndices.has(idx))) continue;
              if (cand.indices.some((idx) => echoedIndices.has(idx))) continue;
              seatedDupIdx = u2;
              break;
            }
            if (seatedDupIdx === -1) continue;
            // Seat the echoed original in-place (bare) and seat the trailing
            // duplicate in-place (`targetBase`), preserving binding + provenance.
            for (const idx of inst.indices) {
              boundIndices.add(idx);
              usedFullIds.add(messages[idx]!.id);
            }
            const dupInst = instances[seatedDupIdx]!;
            usedTargets.add(targetBase);
            for (const idx of dupInst.indices) {
              boundIndices.add(idx);
              usedFullIds.add(messages[idx]!.id);
            }
            recordAssignedTarget(
              rawBase,
              targetBase,
              isProvenanceVerified(prevProvenance, rawBase, targetBase),
            );
          }
        }

        // P1-3C: pre-seat cloned non-key secondary multi-binding targets (e.g.
        // `structuredClone([A_2])` mixed with bare `A, A` under `A -> [A_1, A_2, A_3]`)
        // BEFORE building `multiQueueByRawBase`, so already-resolved targets
        // stay seated in place instead of being displaced to `A_4`, matching
        // `applyRemintBindings` 1:1.
        if (alignedTargetByRawBase === null && prevMultiBindings) {
          const prevMultiTargetSet = new Set<string>();
          for (const [rb] of prevGroupBindings) {
            const mt = prevMultiBindings[rb];
            if (mt && mt.length >= 2) {
              for (const t of mt) prevMultiTargetSet.add(t);
            }
          }
          if (prevMultiTargetSet.size > 0) {
            for (const inst of instances) {
              if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
              if (
                prevMultiTargetSet.has(inst.rawBase) &&
                !prevKeys.has(inst.rawBase) &&
                !coveredBases.has(inst.rawBase)
              ) {
                usedTargets.add(inst.rawBase);
                for (const idx of inst.indices) {
                  boundIndices.add(idx);
                  usedFullIds.add(messages[idx]!.id);
                }
              }
            }
          }
        }

        // Build per-rawBase multi-occurrence target queues when Pass A has
        // persisted >= 2 targets for `rawBase` (P1-C / P1-3C: zero oscillation
        // and symmetric seated-target skipping on mixed cloned subsets).
        const multiQueueByRawBase = new Map<string, string[]>();
        const multiCursorByRawBase = new Map<string, number>();
        if (alignedTargetByRawBase === null && prevMultiBindings) {
          for (const [rb] of prevGroupBindings) {
            const mt = prevMultiBindings[rb];
            if (mt && mt.length >= 2 && !passASeatedBlocked.has(rb)) {
              const available = mt.filter((t) => !usedTargets.has(t));
              if (available.length > 0) {
                multiQueueByRawBase.set(rb, available);
                multiCursorByRawBase.set(rb, 0);
              }
            }
          }
        }

        // Process movable Pass A instances in descending slot order within each
        // root (matching `computeMovableBindingKeys`, so `A_1 -> A_2` vacates
        // `A_1` before `A -> A_1` claims it), preserving occurrence order for
        // instances sharing the same `rawBase`.
        const passAOrder = instances.map((_, idx) => idx);
        passAOrder.sort((ia, ib) => {
          const sa = bindingSlotOrder(instances[ia]!.rawBase, root);
          const sb = bindingSlotOrder(instances[ib]!.rawBase, root);
          if (sb !== sa) return sb - sa;
          return ia - ib;
        });

        const remainingInstancesByRawBase = new Map<string, number>();
        for (const inst of instances) {
          if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
          remainingInstancesByRawBase.set(
            inst.rawBase,
            (remainingInstancesByRawBase.get(inst.rawBase) ?? 0) + 1,
          );
        }

        for (const u of passAOrder) {
          const inst = instances[u]!;
          if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
          const rawBase = inst.rawBase;
          const remInst = remainingInstancesByRawBase.get(rawBase) ?? 0;
          remainingInstancesByRawBase.set(rawBase, Math.max(0, remInst - 1));

          const multiQueue = multiQueueByRawBase.get(rawBase);
          const multiCursor = multiCursorByRawBase.get(rawBase) ?? 0;
          const remainingQueue = multiQueue ? multiQueue.length - multiCursor : 0;

          // When the exact same covered rawBase appears as multiple logical
          // instances in one pass (historical prefix echo + trailing live
          // duplicate(s)), keep earlier echoed/prior-held occurrences bare so
          // the trailing live instance(s) bind cleanly onto established targets.
          const extraPrefixAvailable =
            multiQueue !== undefined
              ? remInst > remainingQueue
              : (instanceCountByRawBase.get(rawBase) ?? 0) > 1 &&
                lastInstanceIdxByRawBase.get(rawBase) !== u;
          if (
            extraPrefixAvailable &&
            coveredBases.has(rawBase) &&
            inst.indices.some(
              (idx) => echoedIndices.has(idx) || prior.has(messages[idx]!.id),
            )
          ) {
            continue;
          }

          let targetBase: string | undefined;
          if (multiQueue !== undefined && multiCursor < multiQueue.length) {
            targetBase = multiQueue[multiCursor]!;
          } else if (multiQueue === undefined) {
            targetBase = resolvePassATarget(rawBase);
          }
          if (targetBase === undefined || targetBase === rawBase) {
            continue;
          }

          // P0-A / P1-C self-healing: ONLY revoke a stale binding when
          // `selfHealIndices` has strong non-tail historical proof.
          if (
            inst.indices.some((idx) => selfHealIndices.has(idx)) &&
            !coveredBases.has(targetBase)
          ) {
            revokedRawBases.add(rawBase);
            continue;
          }

          if (
            usedTargets.has(targetBase) ||
            inst.tails.some((tail) => usedFullIds.has(`${targetBase}${tail}`))
          ) {
            continue;
          }
          if (multiQueue !== undefined) {
            multiCursorByRawBase.set(rawBase, multiCursor + 1);
          }
          usedTargets.add(targetBase);
          for (let p = 0; p < inst.indices.length; p++) {
            const idx = inst.indices[p]!;
            const tail = inst.tails[p]!;
            const minted = `${targetBase}${tail}`;
            next[idx] = { ...messages[idx]!, id: minted };
            boundIndices.add(idx);
            usedFullIds.add(minted);
            touchedIndices.add(idx);
          }
          // P1-1A: preserve verified provenance only when already verified at
          // birth; NEVER upgrade legacy/attested bindings to `"v:"` on warm replay.
          const verified = isProvenanceVerified(prevProvenance, rawBase, targetBase);
          recordAssignedTarget(rawBase, targetBase, verified);
          changed = true;
        }
      }
    }

    const rootContinues = idxs.some(
      (i) =>
        prior.has(messages[i]!.id) ||
        (boundIndices.has(i) && prior.has(next[i]!.id)),
    );
    const liveIds = new Set<string>(usedTargets);
    for (const i of idxs) {
      liveIds.add(baseIdOf(next[i]!.id));
    }

    // Per-rawBase LOGICAL-INSTANCE prior budget (P1-3 / R6-05):
    // `lastPassIds` is partitioned into logical instances identically to
    // incoming `messages`. Consuming one prior instance on an echoed/prior-held
    // occurrence `[A]` spends the entire `[A, A#p1]` prior occurrence so a
    // brand-new `[A, A#p1]` duplicate later in the same turn is NEVER swallowed
    // by a leftover `#p1` count.
    const remainingPriorInstances = new Map<string, number>();
    for (const inst of instances) {
      if (!remainingPriorInstances.has(inst.rawBase)) {
        const c = priorInstanceCountsByBase.get(inst.rawBase) ?? 0;
        if (c > 0) remainingPriorInstances.set(inst.rawBase, c);
      }
    }
    const consumePriorBudget = (inst: LogicalInstance): void => {
      const c = remainingPriorInstances.get(inst.rawBase) ?? 0;
      if (c > 0) remainingPriorInstances.set(inst.rawBase, c - 1);
    };

    let k = 1;
    for (const inst of instances) {
      if (inst.indices.some((idx) => boundIndices.has(idx))) continue;
      const rawBase = inst.rawBase;

      const displacedByBinding = usedTargets.has(rawBase);
      if (!displacedByBinding) {
        const anyEchoed = inst.indices.some((idx) => echoedIndices.has(idx));
        // P1-C / R6-05: an echoed historical instance STILL consumes its whole
        // logical-instance prior quota so a brand-new duplicate (even with
        // different `#pN` shape) later in the SAME turn is never swallowed!
        if (anyEchoed) {
          consumePriorBudget(inst);
          continue;
        }
        if (!hasPriorPass) {
          if (
            !coldLedgerAllowsMint ||
            !inst.indices.some((idx) => coldLedgerAllowsMint(idx, rawBase))
          ) {
            continue;
          }
        }

        const heldByPrior = (remainingPriorInstances.get(rawBase) ?? 0) > 0;
        if (heldByPrior) {
          consumePriorBudget(inst);
          continue;
        }

        const exactCovered = coveredBases.has(rawBase);
        const exactCoveredInactive = inactiveBases.has(rawBase);
        if (!exactCovered && !(exactCoveredInactive && rootContinues)) continue;
        if (
          inst.indices.every(
            (idx) =>
              messages[idx]!.contentType === "reasoning" &&
              reasoningCompanionWillBePruned(messages, idx, coveredBases, prior),
          )
        ) {
          continue;
        }
      }

      while (
        coveredBases.has(`${root}_${k}`) ||
        inactiveBases.has(`${root}_${k}`) ||
        liveIds.has(`${root}_${k}`) ||
        usedTargets.has(`${root}_${k}`) ||
        priorBases.has(`${root}_${k}`) ||
        prior.has(`${root}_${k}`) ||
        inst.tails.some((tail) => usedFullIds.has(`${root}_${k}${tail}`))
      ) {
        k++;
      }
      const mintedBase = `${root}_${k}`;
      liveIds.add(mintedBase);
      usedTargets.add(mintedBase);
      for (let p = 0; p < inst.indices.length; p++) {
        const idx = inst.indices[p]!;
        const tail = inst.tails[p]!;
        const minted = `${mintedBase}${tail}`;
        usedFullIds.add(minted);
        next[idx] = { ...messages[idx]!, id: minted };
        touchedIndices.add(idx);
      }
      recordAssignedTarget(rawBase, mintedBase, true);
      k++;
      changed = true;
    }

    for (const [rb, targets] of assignedTargetsByRawBase) {
      if (targets.length >= 2) {
        nextMultiBindings[rb] = targets;
      }
    }
  }

  // P0-A / P2-B: preserve established bindings whose specific `rawBase` slot
  // was absent from a short/partial request (e.g. a 2-message `agent` /
  // `custom_agent` turn interleaved between full history replays, or a partial
  // chain `[A, X]` / `[A_1, X]` under `{ A: A_1, A_1: A_2 }`).
  // Require strict liveness OR attested dormant provenance:
  // - Live: `targetBase` currently holds a live ref in `messageRefs.byRaw`.
  // - Dormant: `rawBase -> targetBase` carries attested provenance (`"v:"` or
  //   `"a:"`) AND `rawBase` is still covered by a non-expanded, non-retired
  //   block (survives back-to-back short turns after cold SQLite reload).
  // Dead unattested bindings (no live ref AND no provenance) are pruned
  // cleanly in both active and inactive block states.
  if (prevBindings) {
    let liveRefBases: Set<string> | null = null;
    let nonRetiredBlockBases: Set<string> | null = null;
    const usedNextTargets = new Set<string>(Object.values(nextBindings));
    for (const [rawBase, targetBase] of Object.entries(prevBindings)) {
      if (typeof targetBase !== "string" || targetBase.length === 0 || targetBase === rawBase) {
        continue;
      }
      if (nextBindings[rawBase] !== undefined) continue;
      if (revokedRawBases.has(rawBase)) continue;
      if (presentBases.has(rawBase) && !deferredSeatedKeys.has(rawBase)) continue;
      if (usedNextTargets.has(targetBase)) continue;
      if (liveRefBases === null) {
        liveRefBases = new Set<string>();
        for (const id of Object.keys(state.messageRefs.byRaw)) {
          liveRefBases.add(baseIdOf(id));
        }
      }
      const hasLiveRef = liveRefBases.has(targetBase);
      let keep = hasLiveRef;
      if (!keep && isProvenanceAttested(prevProvenance, rawBase, targetBase)) {
        if (nonRetiredBlockBases === null) {
          nonRetiredBlockBases = new Set<string>();
          for (const block of state.blocks) {
            if (block.expanded === true || block.retired === true) continue;
            for (const id of block.effectiveMessageIds) {
              nonRetiredBlockBases.add(baseIdOf(id));
            }
          }
        }
        keep = nonRetiredBlockBases.has(rawBase);
      }
      if (keep) {
        nextBindings[rawBase] = targetBase;
        usedNextTargets.add(targetBase);
        // Never promote an unobserved absent binding to verified-clean; carry
        // `"v:"` only if already verified, else `"a:"` (attested dormant).
        nextProvenance[rawBase] = isProvenanceVerified(
          prevProvenance,
          rawBase,
          targetBase,
        )
          ? `v:${targetBase}`
          : `a:${targetBase}`;
        const prevMulti = prevMultiBindings?.[rawBase];
        if (prevMulti && prevMulti.length >= 2 && nextMultiBindings[rawBase] === undefined) {
          nextMultiBindings[rawBase] = [...prevMulti];
        }
      }
    }
  }

  const bindings =
    Object.keys(nextBindings).length > 0 ? nextBindings : undefined;
  const multiBindings =
    bindings !== undefined && Object.keys(nextMultiBindings).length > 0
      ? nextMultiBindings
      : undefined;
  const provenance =
    bindings !== undefined && Object.keys(nextProvenance).length > 0
      ? nextProvenance
      : undefined;
  const outMessages = changed ? next : messages;
  if (changed && bindings) {
    markResolvedProjection(outMessages, bindings, touchedIndices, multiBindings);
  }
  return {
    messages: outMessages,
    bindings,
    multiBindings,
    provenance,
  };
}

export function remintCoveredLiveIds(
  messages: CoreMessage[],
  state: CompressionState,
): CoreMessage[] {
  return remintCoveredLiveIdsWithBindings(messages, state).messages;
}
