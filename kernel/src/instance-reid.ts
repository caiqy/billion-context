import { baseIdOf } from "./prune.js";
import { refToIndex } from "./refs.js";
import { coveredMessageIds } from "./state.js";
import type { CompressionState, CoreMessage } from "./types.js";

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
 *  targetBase without colliding with an already-seated target in `presentBases`.
 *  Evaluating each cluster from highest slot downward ensures:
 *  - `[A, A_1]` with `{ A: A_1, A_1: A_2 }`: A_1 moves to A_2, so A moves to A_1 -> `[A_1, A_2]`
 *  - `[A_1, A_2]` (already projected): A_2 stays put, so A_1 does NOT collide onto A_2 -> `[A_1, A_2]`
 *  - `[A, A_2]` (partial mix): A_2 stays put, A_1 is free so A moves to A_1 -> `[A_1, A_2]` */
function computeMovableBindingKeys(
  bindings: Record<string, string>,
  presentBases: ReadonlySet<string>,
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

/** Find the longest strictly order-preserving, locally compact chain of
 *  incoming logical points matching a block's ordered unique base sequence. */
function findBestOrderedChain(
  pts: LogicalPoint[],
  unknownPrefix: Int32Array,
): LogicalPoint[] {
  const n = pts.length;
  if (n === 0) return [];
  if (n === 1) return [pts[0]!];

  if (n <= 512) {
    const dpLen = new Int32Array(n);
    const dpPrev = new Int32Array(n);
    const dpStart = new Int32Array(n);
    let bestEnd = 0;
    for (let b = 0; b < n; b++) {
      dpLen[b] = 1;
      dpPrev[b] = -1;
      dpStart[b] = pts[b]!.startIdx;
      const pb = pts[b]!;
      for (let a = 0; a < b; a++) {
        const pa = pts[a]!;
        if (pb.pos <= pa.pos) continue;
        const gap = pb.startIdx - pa.endIdx - 1;
        const maxGap = Math.max(4, (pb.pos - pa.pos) * 3);
        if (gap > maxGap) continue;
        const unknownBetween =
          unknownPrefix[pb.startIdx]! - unknownPrefix[pa.endIdx + 1]!;
        if (unknownBetween > 2) continue;
        const candLen = dpLen[a]! + 1;
        const curLen = dpLen[b]!;
        if (
          candLen > curLen ||
          (candLen === curLen && dpStart[a]! < dpStart[b]!)
        ) {
          dpLen[b] = candLen;
          dpPrev[b] = a;
          dpStart[b] = dpStart[a]!;
        }
      }
      if (
        dpLen[b]! > dpLen[bestEnd]! ||
        (dpLen[b]! === dpLen[bestEnd]! && dpStart[b]! < dpStart[bestEnd]!)
      ) {
        bestEnd = b;
      }
    }
    const chain: LogicalPoint[] = [];
    for (let cur = bestEnd; cur !== -1; cur = dpPrev[cur]!) {
      chain.push(pts[cur]!);
    }
    chain.reverse();
    return chain;
  }

  // O(N log N) fallback for very large blocks (> 512 matched points): split on
  // large unknown gaps, then run strict LIS per compact segment.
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

/** Order-preserving, timeline-anchored historical echo detector (P0-1 / P1-1 / P1-2).
 *
 *  Returns the exact INCOMING INDICES that provably echo an active folded block's
 *  historical messages (not an unordered base-id set, so a same-turn trailing
 *  duplicate instance keeps its own identity and is still reminted).
 *
 *  Guarantees:
 *  - Respects KDD #11 order-first discipline: out-of-order / reversed duplicates
 *    in a live trailing turn never satisfy monotonic alignment.
 *  - Timeline windowing: any occurrence appearing AFTER a message whose known
 *    ref sequence exceeds `blockMaxRef` cannot be an echo of that earlier block.
 *  - Tail protection: never silently swallows a fresh trailing user prompt or
 *    unanchored trailing duplicate batch (preserving covered-reasoning-leak.test.ts).
 *  - Supports both truncated large blocks (>= 4 compact consecutive hits) and
 *    small 1–2 message blocks when backed by strong timeline/adjacent-block anchors. */
function collectWholeBlockEchoIndices(
  messages: CoreMessage[],
  state: CompressionState,
  prior: ReadonlySet<string>,
): Set<number> {
  const n = messages.length;
  const echoed = new Set<number>();
  if (n === 0 || state.blocks.length === 0) return echoed;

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

  const allActiveCoveredBases = new Set<string>();
  interface BlockDescriptor {
    seq: string[];
    posByBase: Map<string, number>;
    minRef: number | null;
    maxRef: number | null;
  }
  const activeDescriptors: BlockDescriptor[] = [];
  for (const block of state.blocks) {
    if (!block.active) continue;
    const seq: string[] = [];
    const posByBase = new Map<string, number>();
    let minRef: number | null = null;
    let maxRef: number | null = null;
    for (const id of block.effectiveMessageIds) {
      const b = baseIdOf(id);
      allActiveCoveredBases.add(b);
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
      activeDescriptors.push({ seq, posByBase, minRef, maxRef });
    }
  }
  if (activeDescriptors.length === 0) return echoed;

  const analyzeBlock = (
    desc: BlockDescriptor,
  ): {
    chain: LogicalPoint[];
    firstIdx: number;
    lastIdx: number;
    totalIndicesInChain: number;
    hasEarlierOrPrefixPosition: boolean;
    hasLaterRefAnchor: boolean;
    unknownBeforeFirst: number;
    unknownInsideChain: number;
  } | null => {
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

    // Prefix sum of "unknown" messages (neither covered by any active block,
    // nor in prior, nor a known historical ref <= maxRef).
    const unknownPrefix = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) {
      const knownHistorical =
        allActiveCoveredBases.has(incomingBases[i]!) ||
        prior.has(messages[i]!.id) ||
        (incomingRefSeq[i] !== null &&
          (maxRef === null || incomingRefSeq[i]! <= maxRef));
      unknownPrefix[i + 1] = unknownPrefix[i]! + (knownHistorical ? 0 : 1);
    }

    // Build logical points inside [0, windowEnd], grouping contiguous sub-ids
    // (e.g. A#0, A#1) that share the same rawBase.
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

    let hasEarlierOrPrefixPosition = firstIdx <= 1 && unknownPrefix[firstIdx]! <= firstIdx;
    if (firstIdx === 0) {
      hasEarlierOrPrefixPosition = true;
    } else if (firstIdx === 1) {
      // Index 0 is typically the opening user prompt (pinned first user) or an
      // earlier historical turn; only reject if index 0 is clearly a newer turn.
      const r0 = incomingRefSeq[0];
      hasEarlierOrPrefixPosition =
        r0 === null || r0 === undefined || maxRef === null || r0 <= maxRef;
    } else {
      hasEarlierOrPrefixPosition = false;
      for (let j = 0; j < firstIdx; j++) {
        const rj = incomingRefSeq[j];
        if (
          echoed.has(j) ||
          prior.has(messages[j]!.id) ||
          allActiveCoveredBases.has(incomingBases[j]!) ||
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

    return {
      chain,
      firstIdx,
      lastIdx,
      totalIndicesInChain,
      hasEarlierOrPrefixPosition,
      hasLaterRefAnchor,
      unknownBeforeFirst: unknownPrefix[firstIdx]!,
      unknownInsideChain: unknownPrefix[lastIdx + 1]! - unknownPrefix[firstIdx]!,
    };
  };

  const confirmedSpans: Array<{ firstIdx: number; lastIdx: number }> = [];

  // Pass 1: medium & large blocks (unique base count >= 3).
  for (const desc of activeDescriptors) {
    const m = desc.seq.length;
    if (m < 3) continue;
    const fit = analyzeBlock(desc);
    if (!fit) continue;
    const matched = fit.chain.length;
    if (matched < 3) continue;
    if (!fit.hasEarlierOrPrefixPosition) continue;

    // Never silently swallow a trailing turn that reaches the end of the request
    // unless the whole request is a prefix rewind from the beginning of history.
    const reachesTail = fit.lastIdx === n - 1;
    if (reachesTail) {
      const cleanPrefixRewind =
        fit.firstIdx <= 1 &&
        fit.unknownBeforeFirst <= 1 &&
        matched * 2 >= m &&
        messages[n - 1]!.role !== "user";
      const fullPrefixRewind =
        fit.firstIdx <= 1 &&
        fit.unknownBeforeFirst <= 1 &&
        matched === m;
      if (!cleanPrefixRewind && !fullPrefixRewind) continue;
    }

    const majorityMatch = matched * 2 >= m;
    const posSpan = fit.chain[matched - 1]!.pos - fit.chain[0]!.pos + 1;
    const truncatedLargeSlice =
      m >= 6 &&
      matched >= 4 &&
      !reachesTail &&
      posSpan <= matched * 2;

    if (majorityMatch || truncatedLargeSlice) {
      for (const pt of fit.chain) {
        for (const idx of pt.indices) echoed.add(idx);
      }
      confirmedSpans.push({ firstIdx: fit.firstIdx, lastIdx: fit.lastIdx });
    }
  }

  // Pass 2: small blocks (1–2 unique bases). Require 100% compact contiguous
  // match, never touching the trailing end of the request, AND strong timeline
  // or adjacent-confirmed-block proof (prevents breaking covered-reasoning-leak).
  for (const desc of activeDescriptors) {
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

    for (const pt of fit.chain) {
      for (const idx of pt.indices) echoed.add(idx);
    }
    confirmedSpans.push({ firstIdx: fit.firstIdx, lastIdx: fit.lastIdx });
  }

  return echoed;
}

/** Idempotent projection of pre-remint message arrays (e.g. host
 *  `originalMessages` / `applyView` handed to `applyCompression`,
 *  `statusReport`, `preflight`, or `persist`) onto the post-remint id space
 *  recorded in `state.remintBindings` (#6057 / P1-3).
 *
 *  Combines two guarantees:
 *  1. WeakMap signature tracking: any array or message instance already
 *     produced by `applyRemintBindings` or `remintCoveredLiveIdsWithBindings`
 *     for the same binding snapshot is a strict fixed point, even on single-
 *     element partial slices (`[A]` -> `[A_1]` -> `[A_1]`).
 *  2. Slot-ordered collision safety: on freshly cloned arrays without WeakMap
 *     marks, keys only advance when their target slot is absent or itself
 *     advancing in this pass, so `[A_1, A_2]` stays `[A_1, A_2]` while
 *     `[A, A_2]` advances `A` to `A_1` -> `[A_1, A_2]`. */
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
  for (const m of messages) presentBases.add(baseIdOf(m.id));
  const movable = computeMovableBindingKeys(bindings, presentBases);

  let changed = false;
  const touched = new Set<number>();
  const out = messages.map((m, idx) => {
    if (RESOLVED_MESSAGE_SIG.get(m) === sig) return m;
    const rawBase = baseIdOf(m.id);
    if (!movable.has(rawBase)) return m;
    const targetBase = bindings[rawBase];
    if (!targetBase || targetBase === rawBase) return m;
    const hash = m.id.indexOf("#");
    const tail = hash > 0 ? m.id.slice(hash) : "";
    changed = true;
    touched.add(idx);
    return { ...m, id: `${targetBase}${tail}` };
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

  // Idempotency guard (P1-3): if the caller fed an already-resolved view from
  // this exact binding snapshot back into processTurn (e.g. acp-status/plugin
  // panel re-runs), return it verbatim without shifting [A_1, A_2] -> [A_2, A_3].
  if (hasAnyPrevBinding && RESOLVED_ARRAY_SIG.get(messages) === prevSig) {
    return { messages, bindings: prevBindings };
  }

  // Pre-feature persisted state has no prior-pass snapshot: fall back to
  // renumber-nothing (0.0.95 semantics) for this one pass UNLESS persisted
  // remintBindings exist (e.g. cold restart / egress-on where lastPassIds was
  // trimmed) — in that case replay established bindings in Pass A while still
  // withholding fresh un-bound remints in Pass B.
  const hasPriorPass = state.lastPassIds !== undefined;
  if (!hasPriorPass && !hasAnyPrevBinding) {
    return { messages, bindings: undefined };
  }
  const prior = new Set(state.lastPassIds ?? []);
  const priorBases = new Set((state.lastPassIds ?? []).map(baseIdOf));
  const echoedIndices = collectWholeBlockEchoIndices(messages, state, prior);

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

    // Pass A (#8135 / P1-2 / P1-3 / P1-4): deterministically replay established
    // remint bindings so Turn N+1 keeps the exact post-remint id minted on Turn N.
    // - Self-healing (P1-2): if an index is proven by order+timeline alignment
    //   to be a historical echo of an active block AND its stale binding target
    //   is NOT covered by any active block, drop the polluted binding so the
    //   original active block reclaims it automatically.
    // - Multi-#tail consistency (P1-4): sibling sub-messages sharing the same
    //   `rawBase` with distinct `#tail` suffixes reuse the same `targetBase`.
    // - Already-resolved views (P1-3): if a cloned post-remint array `[A_1, A_2]`
    //   is re-passed, `movablePrevKeys` prevents shifting `A_1` into `A_2`.
    if (prevGroupBindings && prevGroupBindings.length > 0) {
      const prevKeys = new Set<string>(prevGroupBindings.map((entry) => entry[0]));
      const prevTargets = prevGroupBindings.map((entry) => entry[1]);
      const prevTargetSet = new Set<string>(prevTargets);
      // Count distinct rawBase slots (sibling #tail sub-messages count as one).
      const distinctRawBases: string[] = [];
      for (const i of idxs) {
        const rb = baseIdOf(messages[i]!.id);
        if (!distinctRawBases.includes(rb)) distinctRawBases.push(rb);
      }

      // P1-3 guard for cloned post-remint views fed back into processTurn
      // (e.g. `[A_1, A_2]` when prevBindings is `{ A: A_1, A_1: A_2 }`):
      // every incoming slot is already one of prevTargets AND no pure raw key
      // (`key ∉ prevTargets`) is present, AND at least one terminal target
      // (`target ∉ prevKeys`) is already seated. Contrast with Turn N+1 raw
      // arrival `[A, A_1]` under `{ A: A_1 }`, which carries pure raw key `A`
      // and MUST advance `A -> A_1` and displace the new second copy to `A_2`.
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

          // Re-use already-assigned target for sibling `#tail` sub-messages (P1-4).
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

          // P1-2 self-healing: an index proven to be a historical echo of an
          // active block releases a stale/polluted binding whose target is NOT
          // itself covered by any active block.
          if (echoedIndices.has(i) && !coveredBases.has(targetBase)) {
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

    // #2695: an inactive block's covered id is only renumbered away when the
    // same root shows prior-pass continuity — a whole-root rewind keeps its
    // ids so the block can resurrect.
    const rootContinues = idxs.some(
      (i) =>
        prior.has(messages[i]!.id) ||
        (boundIndices.has(i) && prior.has(next[i]!.id)),
    );
    const liveIds = new Set<string>(usedTargets);
    for (const i of idxs) {
      liveIds.add(baseIdOf(next[i]!.id));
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

      // P1-4: sibling sub-messages of the same logical instance (`A#0`, `A#1`)
      // inherit the SAME minted base (`A_1#0`, `A_1#1`) instead of minting
      // `A_2#1` and clobbering `nextBindings[A]`.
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
