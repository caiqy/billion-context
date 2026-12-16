import { baseIdOf } from "./prune.js";
import { coveredMessageIds } from "./state.js";
import type { CompressionState, CoreMessage } from "./types.js";

// deriveMessageId mints "h_" + 16 lowercase hex, optionally with a within-pass
// cluster suffix "_<n>" and/or a sub-id projection "#<tail>". These are the only
// ids that collide across turns; reserved ids (acp_summary_*, retrieved_*, host
// ids) never do and are left untouched.
const CONTENT_HASH_ROOT = /^h_([0-9a-f]{16})(?:_\d+)?(?:#.*)?$/;

function clusterRoot(id: string): string | null {
  const m = CONTENT_HASH_ROOT.exec(id);
  return m ? `h_${m[1]}` : null;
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

/**
 * Re-mint live messages whose id collides with an already-FOLDED copy of the same
 * content (billion-context #1476), WITHOUT un-covering the folded originals' own
 * resends (#462). Runs as the FIRST pipeline node, before assign-refs and prune,
 * so the re-minted id is what gets ref'd and what prune sees.
 *
 * Two byte-identical shapes carry an exact-covered id and must be told apart:
 *
 * - the folded original's ECHO: stateless hosts resend the full raw history
 *   every turn, so the original re-derives exactly the covered bare id. It was
 *   present in the previous pass's inbound (`state.lastPassIds`) and must KEEP
 *   its id — prune then drops it (it is already summarized) and the first-user
 *   pin keeps a stable ref. Renumbering it (#459) minted a fresh ref and, worse,
 *   made it escape prune's covered check (baseIdOf strips only "#tail", not
 *   "_n"), so folded content rejoined the wire beside its summary every turn.
 * - a genuinely NEW identical instance: absent from the previous pass, present
 *   now. Renumber it to the first "_k" no folded copy claims so assign-refs
 *   mints a distinct ref and prune keeps it (#1476's starvation fix).
 *
 * Ids that are not exactly covered (converter-numbered "_1" second-occurrence
 * forms of a covered root, non-h_ ids, roots without a covered copy) keep the
 * converter's numbering untouched — renumbering those would only churn the
 * prefix cache.
 *
 * INACTIVE blocks (#2695): their covered ids join the dodge set, because a
 * genuinely new instance landing on a dead block's number resurrects the
 * block in sync ("some covered id present") and its summary carrier starts
 * rendering — for content the instance was never part of. Renumbering
 * against a dead block is gated by cluster-root continuity: only when some
 * sibling of the same root was live last pass (the arriving instance is a
 * NEW extension of a continuing cluster). A block that is inactive at
 * pipeline start cannot itself have any covered id in `prior` (sync would
 * have kept it alive otherwise), so "inactive-covered collision + sibling
 * in prior" is exactly the new-extension-onto-dead-block shape. A
 * whole-root arrival that is new to `prior` — a client rewinding to a
 * checkpoint that still holds the folded originals — keeps the converter's
 * ids and the block legitimately resurrects (carrier + prune, the #462
 * economy restored).
 */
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

/** Whole-block echo guard: when a stateless host resumes sending full history
 *  after a short/interleaved pass overwrote `lastPassIds`, every message of an
 *  already-folded active block reappears together in `messages`. Those are
 *  verbatim echoes of the folded block, never fresh duplicate utterances —
 *  reminting them would silently bypass every active fold. Small blocks
 *  (size < 3, e.g. a single reasoning+companion turn) and isolated duplicate
 *  hits (< 50% of a block) keep the normal #1476/#8135 remint path. */
function collectWholeBlockEchoBases(
  messages: CoreMessage[],
  state: CompressionState,
): Set<string> {
  const incomingBases = new Set<string>();
  for (const m of messages) incomingBases.add(baseIdOf(m.id));
  const echoed = new Set<string>();
  for (const block of state.blocks) {
    if (!block.active) continue;
    const effBases = new Set<string>();
    for (const id of block.effectiveMessageIds) effBases.add(baseIdOf(id));
    if (effBases.size < 3) continue;
    let hits = 0;
    for (const base of effBases) {
      if (incomingBases.has(base)) hits++;
    }
    if (hits >= 3 && hits * 2 >= effBases.size) {
      for (const base of effBases) {
        if (incomingBases.has(base)) echoed.add(base);
      }
    }
  }
  return echoed;
}

/** Idempotent projection of pre-remint message arrays (e.g. host
 *  `originalMessages` / `applyView` handed to `applyCompression` or
 *  `statusReport`) onto the post-remint id space recorded in
 *  `state.remintBindings` (#6057 / refs-unresolvable fix). If a root cluster
 *  in `messages` already contains any terminal target id (i.e. caller passed
 *  post-remint messages), that cluster is left untouched so repeated calls
 *  remain a fixed point. */
export function applyRemintBindings(
  messages: CoreMessage[],
  state: CompressionState,
): CoreMessage[] {
  const bindings = state.remintBindings;
  if (!bindings) return messages;
  const entries = Object.entries(bindings);
  if (entries.length === 0) return messages;

  const presentBases = new Set<string>();
  for (const m of messages) presentBases.add(baseIdOf(m.id));

  const keysByRoot = new Map<string, Set<string>>();
  const targetsByRoot = new Map<string, Set<string>>();
  for (const [rawBase, targetBase] of entries) {
    const root = clusterRoot(rawBase);
    if (root === null) continue;
    let ks = keysByRoot.get(root);
    if (!ks) {
      ks = new Set<string>();
      keysByRoot.set(root, ks);
    }
    ks.add(rawBase);
    let ts = targetsByRoot.get(root);
    if (!ts) {
      ts = new Set<string>();
      targetsByRoot.set(root, ts);
    }
    ts.add(targetBase);
  }

  const alreadyRemintedRoots = new Set<string>();
  for (const [root, ts] of targetsByRoot) {
    const ks = keysByRoot.get(root);
    for (const t of ts) {
      if (!ks?.has(t) && presentBases.has(t)) {
        alreadyRemintedRoots.add(root);
        break;
      }
    }
  }

  let changed = false;
  const out = messages.map((m) => {
    const rawBase = baseIdOf(m.id);
    if (!Object.prototype.hasOwnProperty.call(bindings, rawBase)) return m;
    const root = clusterRoot(rawBase);
    if (root !== null && alreadyRemintedRoots.has(root)) return m;
    const targetBase = bindings[rawBase]!;
    if (targetBase === rawBase) return m;
    const hash = m.id.indexOf("#");
    const tail = hash > 0 ? m.id.slice(hash) : "";
    changed = true;
    return { ...m, id: `${targetBase}${tail}` };
  });
  return changed ? out : messages;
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
  const hasAnyPrevBinding =
    prevBindings !== undefined && Object.keys(prevBindings).length > 0;
  if (coveredBases.size === 0 && inactiveBases.size === 0 && !hasAnyPrevBinding) {
    return { messages, bindings: undefined };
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
  const echoedCoveredBases = collectWholeBlockEchoBases(messages, state);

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
  let changed = false;
  for (const [root, idxs] of groups) {
    const prevGroupBindings = prevBindingsByRoot.get(root);
    // Only renumber when some live instance claims an id a folded copy owns
    // (active or inactive) or this root has active remint bindings from the
    // previous pass (#8135).
    const conflict = idxs.some(
      (i) =>
        coveredBases.has(baseIdOf(messages[i]!.id)) ||
        inactiveBases.has(baseIdOf(messages[i]!.id)),
    );
    if (!conflict && !prevGroupBindings) continue;

    const boundIndices = new Set<number>();
    const usedTargets = new Set<string>();

    // Pass A (#8135): deterministically replay established remint bindings so
    // Turn N+1 keeps the exact post-remint id minted on Turn N (zero ref churn,
    // prefix cache intact, and newly folded reminted ids stay folded).
    if (prevGroupBindings && prevGroupBindings.length > 0) {
      const prevTargets = prevGroupBindings.map((entry) => entry[1]);
      let alignedTargets: string[] | null = null;
      if (idxs.length < prevTargets.length) {
        const headCovered = coveredBases.has(prevTargets[0]!);
        const tailLive = !coveredBases.has(prevTargets[prevTargets.length - 1]!);
        if (headCovered && tailLive) {
          alignedTargets = prevTargets.slice(prevTargets.length - idxs.length);
        }
      }
      for (let pos = 0; pos < idxs.length; pos++) {
        const i = idxs[pos]!;
        const id = messages[i]!.id;
        const rawBase = baseIdOf(id);
        let targetBase: string | undefined;
        if (alignedTargets !== null) {
          targetBase = alignedTargets[pos];
        } else if (
          prevBindings &&
          Object.prototype.hasOwnProperty.call(prevBindings, rawBase)
        ) {
          targetBase = prevBindings[rawBase];
        }
        if (
          targetBase === undefined ||
          targetBase === rawBase ||
          usedTargets.has(targetBase)
        ) {
          continue;
        }
        const hash = id.indexOf("#");
        const tail = hash > 0 ? id.slice(hash) : "";
        const minted = `${targetBase}${tail}`;
        next[i] = { ...messages[i]!, id: minted };
        boundIndices.add(i);
        usedTargets.add(targetBase);
        nextBindings[rawBase] = targetBase;
        changed = true;
      }
    }

    // #2695: an inactive block's covered id is only renumbered away when the
    // same root shows prior-pass continuity (see header) — a whole-root
    // rewind keeps its ids so the block can resurrect.
    const rootContinues = idxs.some(
      (i) =>
        prior.has(messages[i]!.id) ||
        (boundIndices.has(i) && prior.has(next[i]!.id)),
    );
    // Renumbered ids must dodge both folded-claimed numbers and ids other
    // live instances of this root already hold (untouched ones keep theirs).
    const liveIds = new Set<string>(usedTargets);
    for (const i of idxs) {
      liveIds.add(baseIdOf(next[i]!.id));
    }
    let k = 1;
    for (const i of idxs) {
      if (boundIndices.has(i)) continue;
      const id = messages[i]!.id;
      const rawBase = baseIdOf(id);
      const displacedByBinding = usedTargets.has(rawBase);
      if (!displacedByBinding) {
        if (!hasPriorPass) continue;
        if (echoedCoveredBases.has(rawBase)) continue;
        const exactCovered = coveredBases.has(rawBase);
        const exactCoveredInactive = inactiveBases.has(rawBase);
        // Only a genuinely new instance is renumbered: its exact id is claimed
        // by a folded copy AND it was absent from the previous pass. Everything
        // else — the folded original's own resend (prior.has), converter-numbered
        // "_n" forms that no folded copy claims, the live un-folded bare, and
        // (#2695) a whole-root rewind onto an inactive block — keeps the
        // converter's numbering; renumbering those would only churn the
        // prefix cache and let summarized content escape prune (#462).
        if (prior.has(id)) continue;
        if (!exactCovered && !(exactCoveredInactive && rootContinues)) continue;
        // Hosts that strip thinking blocks on one turn (e.g. model switch or
        // keep:0) and restore them on the next leave a covered reasoning core
        // absent from `prior` while its folded companion stayed in `prior`;
        // re-minting it would leak historical thinking past prune.
        if (
          messages[i]!.contentType === "reasoning" &&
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
      )
        k++;
      const hash = id.indexOf("#");
      const tail = hash > 0 ? id.slice(hash) : "";
      const mintedBase = `${root}_${k}`;
      const minted = `${mintedBase}${tail}`;
      liveIds.add(mintedBase);
      usedTargets.add(mintedBase);
      nextBindings[rawBase] = mintedBase;
      next[i] = { ...messages[i]!, id: minted };
      k++;
      changed = true;
    }
  }
  return {
    messages: changed ? next : messages,
    bindings: Object.keys(nextBindings).length > 0 ? nextBindings : undefined,
  };
}

export function remintCoveredLiveIds(
  messages: CoreMessage[],
  state: CompressionState,
): CoreMessage[] {
  return remintCoveredLiveIdsWithBindings(messages, state).messages;
}
