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

function bindingsSignature(bindings: Record<string, string>): string {
  const keys = Object.keys(bindings);
  if (keys.length === 0) return "";
  keys.sort();
  let out = "";
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]!;
    if (i > 0) out += ";";
    out += `${k}=${bindings[k]!}`;
  }
  return out;
}

function markResolvedProjection(
  messages: CoreMessage[],
  bindings: Record<string, string> | undefined,
  touchedIndices?: ReadonlySet<number>,
): void {
  if (!bindings) return;
  const sig = bindingsSignature(bindings);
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
}

function bindingSlotOrder(base: string, root: string): number {
  if (base === root) return 0;
  if (base.startsWith(`${root}_`)) {
    const n = Number(base.slice(root.length + 1));
    if (Number.isInteger(n) && n > 0) return n;
  }
  return Number.MAX_SAFE_INTEGER;
}

/** Determine which rawBase keys in `bindings` can safely advance to their
 *  targetBase without colliding with an already-seated or pinned target in
 *  `presentBases` (P1-A: pinned WeakMap-resolved elements never move and
 *  block upstream keys from shifting on top of them). */
function computeMovableBindingKeys(
  bindings: Record<string, string>,
  presentBases: ReadonlySet<string>,
  pinnedBases: ReadonlySet<string> = new Set(),
): Set<string> {
  const byRoot = new Map<string, Array<[string, string]>>();
  for (const [rawBase, targetBase] of Object.entries(bindings)) {
    if (targetBase === rawBase) continue;
    const root = clusterRoot(rawBase) ?? rawBase;
    const list = byRoot.get(root);
    if (list) list.push([rawBase, targetBase]);
    else byRoot.set(root, [[rawBase, targetBase]]);
  }
  const movable = new Set<string>();
  for (const [root, list] of byRoot) {
    list.sort(
      (a, b) => bindingSlotOrder(b[0], root) - bindingSlotOrder(a[0], root),
    );
    for (const [rawBase, targetBase] of list) {
      if (!presentBases.has(rawBase)) continue;
      if (pinnedBases.has(rawBase)) continue;
      if (pinnedBases.has(targetBase)) continue;
      if (!presentBases.has(targetBase) || movable.has(targetBase)) {
        movable.add(rawBase);
      }
    }
  }
  return movable;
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
  unknownPrefix: Int32Array,
): LogicalPoint[] {
  const n = pts.length;
  if (n === 0) return [];
  if (n === 1) return [pts[0]!];

  let bestChain: LogicalPoint[] = [];
  let segStart = 0;
  for (let i = 1; i <= n; i++) {
    const split =
      i === n ||
      unknownPrefix[pts[i]!.startIdx]! - unknownPrefix[pts[i - 1]!.endIdx + 1]! >
        2;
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
  for (let i = 0; i < n; i++) {
    const id = messages[i]!.id;
    const b = baseIdOf(id);
    incomingBases[i] = b;
    incomingRefSeq[i] = refSeqByRaw.get(id) ?? refSeqByBase.get(b) ?? null;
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
    let isPollutedInactive = false;
    if (!block.active) {
      // P1-C: restricted self-heal for an inactive block ONLY when it was NOT
      // explicitly expanded/retired, is NOT superseded by active coverage, AND
      // carries strong evidence of prior remint pollution (majority of its
      // bases have stale un-covered bindings in `prevBindings` and `hasPriorPass`
      // is present so cold-restart legitimate bindings are never revoked).
      if (
        !hasPriorPass ||
        !prevBindings ||
        block.expanded === true ||
        block.retired === true
      ) {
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

  const analyzeBlock = (desc: BlockDescriptor) => {
    const { posByBase, maxRef } = desc;
    // Timeline upper bound: nothing AFTER the first non-block message with a
    // strictly newer ref sequence can be a historical echo of this block.
    let windowEnd = n - 1;
    if (maxRef !== null) {
      for (let i = 0; i < n; i++) {
        if (posByBase.has(incomingBases[i]!)) continue;
        const r = incomingRefSeq[i];
        if (r !== null && r !== undefined && r > maxRef) {
          windowEnd = i - 1;
          break;
        }
      }
    }
    if (windowEnd < 0) return null;

    // Prefix sum of genuinely unknown messages (neither covered by any
    // candidate block, nor in prior, nor a known historical ref <= maxRef).
    const unknownPrefix = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) {
      const ri = incomingRefSeq[i];
      const knownHistorical =
        allCandidateCoveredBases.has(incomingBases[i]!) ||
        prior.has(messages[i]!.id) ||
        (ri !== null && ri !== undefined && (maxRef === null || ri <= maxRef));
      unknownPrefix[i + 1] = unknownPrefix[i]! + (knownHistorical ? 0 : 1);
    }

    const pts: LogicalPoint[] = [];
    for (let i = 0; i <= windowEnd; i++) {
      const base = incomingBases[i]!;
      const pos = posByBase.get(base);
      if (pos === undefined) continue;
      const last = pts.length > 0 ? pts[pts.length - 1]! : undefined;
      if (last && last.base === base && last.endIdx === i - 1) {
        last.endIdx = i;
        last.indices.push(i);
      } else {
        pts.push({ startIdx: i, endIdx: i, indices: [i], pos, base });
      }
    }
    if (pts.length === 0) return null;

    const chain = findBestOrderedChain(pts, unknownPrefix);
    if (chain.length === 0) return null;
    const firstIdx = chain[0]!.startIdx;
    const lastIdx = chain[chain.length - 1]!.endIdx;
    let totalIndicesInChain = 0;
    for (const pt of chain) totalIndicesInChain += pt.indices.length;

    // P0-A fix: index 0 MUST be a proven historical anchor when firstIdx === 1;
    // a brand-new unknown opening message (`r0 === null`, not in prior, not in
    // any block) can NEVER vouch for a trailing duplicate sequence after it.
    let hasEarlierOrPrefixPosition = false;
    if (firstIdx === 0) {
      hasEarlierOrPrefixPosition = true;
    } else if (firstIdx === 1) {
      const r0 = incomingRefSeq[0];
      const knownIndex0 =
        prior.has(messages[0]!.id) ||
        allCandidateCoveredBases.has(incomingBases[0]!) ||
        (r0 !== null && r0 !== undefined && (maxRef === null || r0 <= maxRef));
      // Also accept a non-tail historical prefix when there are known
      // subsequent messages/blocks after this block (e.g. cold synthetic tests
      // with an unref'd opening pin followed by a 50+ message folded prefix and
      // a live tail — never when the chain reaches the end of the request).
      hasEarlierOrPrefixPosition =
        knownIndex0 || (lastIdx < n - 1 && chain.length >= 3);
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

    let hasLaterRefAnchor = false;
    if (maxRef !== null) {
      for (let j = lastIdx + 1; j < n; j++) {
        const r = incomingRefSeq[j];
        if (r !== null && r !== undefined && r > maxRef) {
          hasLaterRefAnchor = true;
          break;
        }
      }
    }

    // P0-A cold-restart timeline proof: if an existing binding target for any
    // message in this chain already has a live ref in `messageRefs.byRaw` AND
    // some non-block message BEFORE `firstIdx` has a smaller live ref, then
    // these bound targets were created strictly AFTER that preceding anchor —
    // they are legitimate later duplicates, NOT historical echoes.
    let precededByOlderLiveAnchorForBoundTargets = false;
    if (prevBindings) {
      let minBoundTargetRef: number | null = null;
      for (const pt of chain) {
        const bound = prevBindings[pt.base];
        if (typeof bound === "string" && bound !== pt.base) {
          const br = refSeqByBase.get(bound) ?? null;
          if (br !== null && (minBoundTargetRef === null || br < minBoundTargetRef)) {
            minBoundTargetRef = br;
          }
        }
      }
      if (minBoundTargetRef !== null) {
        for (let j = 0; j < firstIdx; j++) {
          if (posByBase.has(incomingBases[j]!)) continue;
          if (echoed.has(j)) continue;
          const rj = incomingRefSeq[j];
          if (rj !== null && rj !== undefined && rj < minBoundTargetRef) {
            // Skip index 0 only if it is the opening user pin (ref 1) before a
            // real historical block starting at index 1; any later anchor
            // (j >= 1) strictly between the opening pin and this chain proves
            // the chain sits AFTER newer live history.
            if (j >= 1) {
              precededByOlderLiveAnchorForBoundTargets = true;
              break;
            }
          }
        }
      }
    }

    return {
      chain,
      firstIdx,
      lastIdx,
      totalIndicesInChain,
      hasEarlierOrPrefixPosition,
      hasLaterRefAnchor,
      unknownBeforeFirst: unknownPrefix[firstIdx]!,
      unknownInsideChain: unknownPrefix[lastIdx + 1]! - unknownPrefix[firstIdx]!,
      precededByOlderLiveAnchorForBoundTargets,
    };
  };

  const confirmedSpans: Array<{ firstIdx: number; lastIdx: number }> = [];

  // Pass 1: medium & large blocks (unique base count >= 3).
  for (const desc of descriptors) {
    const m = desc.seq.length;
    if (m < 3) continue;
    const fit = analyzeBlock(desc);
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
        hasPriorPass &&
        !reachesTail &&
        !fit.precededByOlderLiveAnchorForBoundTargets &&
        majorityMatch;
      for (const pt of fit.chain) {
        for (const idx of pt.indices) {
          echoed.add(idx);
          if (eligibleForSelfHeal) selfHeal.add(idx);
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
    const fit = analyzeBlock(desc);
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
      hasPriorPass &&
      !fit.precededByOlderLiveAnchorForBoundTargets &&
      (fit.hasLaterRefAnchor || hasConfirmedLaterBlock);
    for (const pt of fit.chain) {
      for (const idx of pt.indices) {
        echoed.add(idx);
        if (eligibleForSelfHeal) selfHeal.add(idx);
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
  if (!bindings) return messages;
  const sig = bindingsSignature(bindings);
  if (sig.length === 0) return messages;
  if (RESOLVED_ARRAY_SIG.get(messages) === sig) return messages;

  const presentBases = new Set<string>();
  const pinnedBases = new Set<string>();
  const exactIdLastIndex = new Map<string, number>();
  const exactIdCounts = new Map<string, number>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    const b = baseIdOf(m.id);
    presentBases.add(b);
    if (RESOLVED_MESSAGE_SIG.get(m) === sig) {
      pinnedBases.add(b);
    }
    exactIdLastIndex.set(m.id, i);
    exactIdCounts.set(m.id, (exactIdCounts.get(m.id) ?? 0) + 1);
  }

  const coveredBases = new Set<string>();
  for (const id of coveredMessageIds(state)) coveredBases.add(baseIdOf(id));

  const movable = computeMovableBindingKeys(bindings, presentBases, pinnedBases);

  // Track occupied full ids among non-moving messages to guarantee zero
  // duplicate full ids introduced by projection (P1-A invariant).
  const finalOccupiedFullIds = new Set<string>();
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i]!;
    const rawBase = baseIdOf(m.id);
    const isPinned = RESOLVED_MESSAGE_SIG.get(m) === sig;
    const isPrefixDuplicate =
      (exactIdCounts.get(m.id) ?? 0) > 1 &&
      exactIdLastIndex.get(m.id) !== i &&
      coveredBases.has(rawBase);
    if (isPinned || isPrefixDuplicate || !movable.has(rawBase)) {
      finalOccupiedFullIds.add(m.id);
    }
  }

  let changed = false;
  const touched = new Set<number>();
  const out = messages.map((m, idx) => {
    if (RESOLVED_MESSAGE_SIG.get(m) === sig) return m;
    const rawBase = baseIdOf(m.id);
    if (!movable.has(rawBase)) return m;
    const targetBase = bindings[rawBase];
    if (!targetBase || targetBase === rawBase) return m;
    // P1-A: when the exact same covered raw id appears both as a historical
    // prefix echo and as a trailing duplicate, keep the prefix echo bare and
    // project only the trailing duplicate.
    if (
      (exactIdCounts.get(m.id) ?? 0) > 1 &&
      exactIdLastIndex.get(m.id) !== idx &&
      coveredBases.has(rawBase)
    ) {
      return m;
    }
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
  markResolvedProjection(out, bindings, touched);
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
  const prevSig = prevBindings ? bindingsSignature(prevBindings) : "";
  const hasAnyPrevBinding = prevSig.length > 0;
  if (coveredBases.size === 0 && inactiveBases.size === 0 && !hasAnyPrevBinding) {
    return { messages, bindings: undefined };
  }

  // Idempotency guard (P1-A): if the caller fed an already-resolved view from
  // this exact binding snapshot back into processTurn, return it verbatim.
  if (hasAnyPrevBinding && RESOLVED_ARRAY_SIG.get(messages) === prevSig) {
    return { messages, bindings: prevBindings };
  }

  const hasPriorPass = state.lastPassIds !== undefined;
  if (!hasPriorPass && !hasAnyPrevBinding) {
    return { messages, bindings: undefined };
  }
  const prior = new Set(state.lastPassIds ?? []);
  const priorBases = new Set((state.lastPassIds ?? []).map(baseIdOf));
  const { echoedIndices, selfHealIndices } = collectHistoricalEchoIndices(
    messages,
    state,
    prior,
    hasPriorPass,
    coveredBases,
  );

  const presentBases = new Set<string>();
  for (const m of messages) presentBases.add(baseIdOf(m.id));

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
    const boundTargetByRawBase = new Map<string, string>();

    // Pass A (#8135 / P0-A / P1-A / P1-B / P1-C): deterministically replay
    // established remint bindings.
    if (prevGroupBindings && prevGroupBindings.length > 0) {
      const prevKeys = new Set<string>(prevGroupBindings.map((entry) => entry[0]));
      const prevTargets = prevGroupBindings.map((entry) => entry[1]);
      const prevTargetSet = new Set<string>(prevTargets);
      const distinctRawBases: string[] = [];
      for (const i of idxs) {
        const rb = baseIdOf(messages[i]!.id);
        if (!distinctRawBases.includes(rb)) distinctRawBases.push(rb);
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

        for (const i of idxs) {
          const m = messages[i]!;
          if (hasAnyPrevBinding && RESOLVED_MESSAGE_SIG.get(m) === prevSig) {
            boundIndices.add(i);
            const curBase = baseIdOf(m.id);
            usedTargets.add(curBase);
            usedFullIds.add(m.id);
            continue;
          }
          const id = m.id;
          const rawBase = baseIdOf(id);
          const hash = id.indexOf("#");
          const tail = hash > 0 ? id.slice(hash) : "";

          const siblingTarget = boundTargetByRawBase.get(rawBase);
          if (siblingTarget !== undefined) {
            const minted = `${siblingTarget}${tail}`;
            if (!usedFullIds.has(minted)) {
              next[i] = { ...m, id: minted };
              boundIndices.add(i);
              usedFullIds.add(minted);
              touchedIndices.add(i);
              changed = true;
              continue;
            }
          }

          let targetBase: string | undefined;
          if (alignedTargetByRawBase !== null) {
            targetBase = alignedTargetByRawBase.get(rawBase);
          } else if (
            prevBindings &&
            Object.prototype.hasOwnProperty.call(prevBindings, rawBase)
          ) {
            targetBase = prevBindings[rawBase];
          }

          if (targetBase === undefined || targetBase === rawBase) {
            continue;
          }

          // P0-A / P1-C self-healing: ONLY revoke a stale binding when
          // `selfHealIndices` has strong non-tail historical proof (never on
          // cold restart where `!hasPriorPass`, never when `targetBase` is
          // covered by an active block).
          if (selfHealIndices.has(i) && !coveredBases.has(targetBase)) {
            continue;
          }

          const minted = `${targetBase}${tail}`;
          if (usedTargets.has(targetBase) || usedFullIds.has(minted)) {
            continue;
          }
          next[i] = { ...m, id: minted };
          boundIndices.add(i);
          usedTargets.add(targetBase);
          usedFullIds.add(minted);
          boundTargetByRawBase.set(rawBase, targetBase);
          nextBindings[rawBase] = targetBase;
          touchedIndices.add(i);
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

    // P1-B: group remaining unbound indices by logical instance (`rawBase`
    // with distinct `#tail` sub-messages) so sibling sub-messages make ONE
    // unified keep-vs-mint decision instead of splitting `A#0` / `A_1#1` when
    // only `A#0` was present in `prior`.
    const priorHeldRawBases = new Set<string>();
    const echoedRawBases = new Set<string>();
    for (const i of idxs) {
      if (boundIndices.has(i)) continue;
      const id = messages[i]!.id;
      const rb = baseIdOf(id);
      if (id.includes("#")) {
        if (prior.has(id)) priorHeldRawBases.add(rb);
        if (echoedIndices.has(i)) echoedRawBases.add(rb);
      }
    }

    const mintedTargetByRawBase = new Map<string, string>();
    let k = 1;
    for (const i of idxs) {
      if (boundIndices.has(i)) continue;
      const m = messages[i]!;
      const id = m.id;
      const rawBase = baseIdOf(id);
      const hash = id.indexOf("#");
      const tail = hash > 0 ? id.slice(hash) : "";

      const existingMintedBase = mintedTargetByRawBase.get(rawBase);
      if (existingMintedBase !== undefined) {
        const siblingMinted = `${existingMintedBase}${tail}`;
        if (!usedFullIds.has(siblingMinted)) {
          usedFullIds.add(siblingMinted);
          next[i] = { ...m, id: siblingMinted };
          touchedIndices.add(i);
          changed = true;
          continue;
        }
      }

      const displacedByBinding = usedTargets.has(rawBase);
      if (!displacedByBinding) {
        if (!hasPriorPass) continue;
        if (echoedIndices.has(i)) continue;
        if (tail.length > 0 && (priorHeldRawBases.has(rawBase) || echoedRawBases.has(rawBase))) {
          // P1-B: sibling sub-message of the same logical instance (`A#0`, `A#1`)
          // stays unified with its prior/echoed sibling instead of splitting.
          continue;
        }
        const exactCovered = coveredBases.has(rawBase);
        const exactCoveredInactive = inactiveBases.has(rawBase);
        if (prior.has(id)) continue;
        if (!exactCovered && !(exactCoveredInactive && rootContinues)) continue;
        if (
          m.contentType === "reasoning" &&
          reasoningCompanionWillBePruned(messages, i, coveredBases, prior)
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
        prior.has(`${root}_${k}`)
      ) {
        k++;
      }
      const mintedBase = `${root}_${k}`;
      const minted = `${mintedBase}${tail}`;
      liveIds.add(mintedBase);
      usedTargets.add(mintedBase);
      usedFullIds.add(minted);
      if (!mintedTargetByRawBase.has(rawBase)) {
        mintedTargetByRawBase.set(rawBase, mintedBase);
      }
      if (nextBindings[rawBase] === undefined) {
        nextBindings[rawBase] = mintedBase;
      }
      next[i] = { ...m, id: minted };
      touchedIndices.add(i);
      k++;
      changed = true;
    }
  }

  const bindings =
    Object.keys(nextBindings).length > 0 ? nextBindings : undefined;
  const outMessages = changed ? next : messages;
  if (changed && bindings) {
    markResolvedProjection(outMessages, bindings, touchedIndices);
  }
  return {
    messages: outMessages,
    bindings,
  };
}

export function remintCoveredLiveIds(
  messages: CoreMessage[],
  state: CompressionState,
): CoreMessage[] {
  return remintCoveredLiveIdsWithBindings(messages, state).messages;
}
