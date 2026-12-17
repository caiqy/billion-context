// #3129: CloudCode / Antigravity `v1internal` wire dialect adapter (host-side).
//
// Antigravity's language_server + agy CLI do NOT talk plain Gemini. They POST to
// `/v1internal:{streamGenerateContent|generateContent|countTokens}` with a
// CloudCode OUTER ENVELOPE around the standard GenerateContentRequest, and they
// receive the response wrapped back in an envelope. Pure string/object shuffling
// here — no kernel involvement, no state. The kernel only ever sees the
// UNWRAPPED standard shape; this module is the dialect boundary.
//
//   request  { project, requestId, model, userAgent, requestType,
//              request: { contents, systemInstruction, tools, generationConfig,
//                        sessionId } }
//   response { response: <GenerateContentResponse>, traceId, metadata }
//
// The inner request.sessionId is constant across ALL windows/sessions (signed
// int64 of the FNV-1a empty-string hash, "-3750763034362895579") — it must NOT
// be used as conversation identity; extractConversationId does that instead.

import { createHash } from "node:crypto";
import { defaultCountTokens } from "acp-kernel";
import { normalizeSseLineEndings, finalizeSseLineEndings } from "./sse-util.js";

const V1_MODEL_ENDPOINTS = ["streamGenerateContent", "generateContent", "countTokens"] as const;

// The proxy sees these as `/bili/<origin>/v1internal:<ep>` (or bare
// `/v1internal:<ep>` in tests), so match the endpoint by suffix rather than by
// exact whole-path equality.
function isV1InternalPath(urlPath: string): boolean {
    const p = urlPath.split("?", 2)[0];
    return V1_MODEL_ENDPOINTS.some((e) => p.endsWith("/v1internal:" + e));
}

/** Antigravity replaces the history under the same Conversation ID. Match
 * the client's entire leading frame, never a mention in a later prompt. */
export function isV1ContextSummary(urlPath: string, first: { role: string; text?: string } | undefined): boolean {
    if (!isV1InternalPath(urlPath) || first?.role !== "user" || !first.text) return false;
    const text = first.text.trim();
    return /^\x3cCONTEXT_SUMMARY>\r?\nThe following is a summary of the conversation history that has been truncated to fit within the context window:\r?\n/.test(text)
        && text.endsWith("\x3c/CONTEXT_SUMMARY>");
}

// The `/v1internal:*` path is Antigravity-exclusive (a standard Gemini call
// never lands there), so within it any object `request` field unambiguously
// marks a CloudCode envelope — no need to inspect the inner shape (which keeps
// countTokens variants whose inner may lack `contents` covered).
export function isV1InternalRequest(urlPath: string, parsed: unknown): boolean {
    if (!isV1InternalPath(urlPath)) return false;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
    const req = (parsed as Record<string, unknown>).request;
    return !!req && typeof req === "object" && !Array.isArray(req);
}

export function unwrapV1Internal(
    parsed: Record<string, unknown>,
): { inner: Record<string, unknown>; meta: Record<string, unknown>; model?: string } {
    const meta: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(parsed)) {
        if (k === "request") continue;
        meta[k] = v;
    }
    const innerReq = parsed.request;
    const inner: Record<string, unknown> = innerReq && typeof innerReq === "object" && !Array.isArray(innerReq)
        ? { ...(innerReq as Record<string, unknown>) }
        : { contents: [] };
    const model = typeof meta.model === "string" ? meta.model : undefined;
    return { inner, meta, model };
}

export function wrapV1Internal(inner: Record<string, unknown>, meta: Record<string, unknown>): Record<string, unknown> {
    return { ...meta, request: inner };
}

const CONVERSATION_ID_RE = /Conversation ID:\s*([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/;

function systemInstructionText(inner: Record<string, unknown>): string {
    const si = inner.systemInstruction;
    if (typeof si === "string") return si;
    if (si && typeof si === "object" && !Array.isArray(si)) {
        const parts = (si as { parts?: unknown }).parts;
        if (Array.isArray(parts)) {
            return parts.map((p) => {
                if (typeof p === "string") return p;
                if (p && typeof p === "object") {
                    const t = (p as { text?: unknown }).text;
                    return typeof t === "string" ? t : "";
                }
                return "";
            }).join("\n");
        }
    }
    return "";
}

// Stable per-conversation UUID from the `<user_information>` block; null when
// absent (pure-CLI sessions) so the caller falls back to content-prefix affinity.
export function extractConversationId(inner: Record<string, unknown>): string | null {
    const m = CONVERSATION_ID_RE.exec(systemInstructionText(inner));
    return m ? m[1] : null;
}

// Request types that denote the MAIN conversation loop (managed by the ACP
// state machine). Everything else is a background utility call (checkpoint,
// agent_monitoring, ...) and passes through verbatim. `custom_agent` is the
// main loop when agy is started with `--agent <name>` (a custom agent from
// .agents/agents/<name>.md): it must be managed exactly like `agent` (#8184),
// not swept into the background-passthrough branch.
const V1_MAIN_LOOP_REQUEST_TYPES = new Set(["agent", "custom_agent"]);

// Background utility call → verbatim passthrough, never enters the ACP state
// machine (#3129): requestType is not a main-loop type (agent/custom_agent),
// OR (no Conversation ID AND no tools AND a flash-lite micro-model).
export function isV1BackgroundSideRequest(meta: Record<string, unknown>, inner: Record<string, unknown>): boolean {
    const requestType = typeof meta.requestType === "string" ? meta.requestType : undefined;
    if (requestType !== undefined && !V1_MAIN_LOOP_REQUEST_TYPES.has(requestType)) return true;
    if (extractConversationId(inner) !== null) return false;
    const tools = inner.tools;
    if (Array.isArray(tools) && tools.length > 0) return false;
    const model = typeof meta.model === "string" ? meta.model : "";
    return model.includes("flash-lite");
}

// #6457: a CloudCode/Antigravity `requestType=checkpoint` background side
// request packs the FULL uncompressed local history into inner.contents.
// Forwarding it verbatim past the upstream window is a guaranteed 400 ("input
// token count exceeds the maximum number of tokens") that Antigravity treats as
// fatal — it terminates the whole agent loop. Shrink the contents to fit a token
// budget: keep the first user instruction (the anchor — the original task) plus
// the most recent contiguous tail that fits, role-alternation-safe at the join
// (two consecutive same-role entries are rejected by Gemini). A pathological
// single giant anchor that alone exceeds the budget is returned alone with
// fits=false so the caller blocks it (413) instead of forwarding a guaranteed 400.
interface V1TruncateResult {
    contents: Array<Record<string, unknown>>;
    truncated: boolean;
    fits: boolean;
}

function v1PartTokens(p: unknown): number {
    if (typeof p === "string") return defaultCountTokens(p);
    if (!p || typeof p !== "object") return 0;
    const rec = p as Record<string, unknown>;
    const t = rec.text;
    if (
        typeof t === "string" &&
        rec.functionCall === undefined &&
        rec.functionResponse === undefined &&
        rec.inlineData === undefined &&
        rec.fileData === undefined
    ) {
        return defaultCountTokens(t);
    }
    if (rec.inlineData !== undefined || rec.fileData !== undefined) {
        // Media blobs (base64 inlineData / fileData) are billed as image/media
        // tokens, NOT base64 text chars; count only non-media text if present.
        return typeof t === "string" ? defaultCountTokens(t) : 0;
    }
    // Count functionCall / functionResponse payloads (including nested
    // `response.data` business text that estimateRawBodyTokens skips),
    // excluding opaque cryptographic thoughtSignature fields.
    const { thoughtSignature: _s1, thought_signature: _s2, ...countable } = rec;
    try {
        return defaultCountTokens(JSON.stringify(countable));
    } catch {
        return typeof t === "string" ? defaultCountTokens(t) : 0;
    }
}

function v1ContentTokens(entry: Record<string, unknown>): number {
    const parts = entry.parts;
    if (typeof parts === "string") return defaultCountTokens(parts);
    if (!Array.isArray(parts)) return 0;
    let tokens = 0;
    for (const p of parts) {
        tokens += v1PartTokens(p);
    }
    return tokens;
}

/** P2-3: part-aware token estimate for v1internal side-requests (`checkpoint`)
 *  matching `truncateV1ContentsForBudget`'s exact per-content accounting so
 *  tool outputs with nested `data`/`url` fields never bypass the pre-gate. */
export function estimateV1SideRequestTokens(
    inner: Record<string, unknown>,
    overheadTokens: number,
): number {
    const contents = inner.contents;
    if (!Array.isArray(contents)) return overheadTokens;
    let total = overheadTokens;
    for (const c of contents) {
        if (c && typeof c === "object") {
            total += v1ContentTokens(c as Record<string, unknown>);
        }
    }
    return total;
}

function partsArrayOf(entry: Record<string, unknown>): unknown[] {
    const p = entry.parts;
    if (Array.isArray(p)) return p;
    if (typeof p === "string") return [{ text: p }];
    return [];
}

function isFunctionResponsePart(part: unknown): boolean {
    return part !== null && typeof part === "object" && (part as Record<string, unknown>).functionResponse !== undefined;
}

function hasFunctionResponsePart(entry: Record<string, unknown>): boolean {
    const parts = entry.parts;
    if (!Array.isArray(parts)) return false;
    return parts.some(isFunctionResponsePart);
}

function stripOrphanedFunctionResponses(entry: Record<string, unknown>): Record<string, unknown> | undefined {
    const keptParts = partsArrayOf(entry).filter((p) => !isFunctionResponsePart(p));
    if (keptParts.length === 0) return undefined;
    return { ...entry, parts: keptParts };
}

function salvageTrailingPartsForBudget(
    entry: Record<string, unknown>,
    budget: number,
): Record<string, unknown> | undefined {
    if (budget <= 0) return undefined;
    const clean = hasFunctionResponsePart(entry) ? stripOrphanedFunctionResponses(entry) : entry;
    if (clean === undefined) return undefined;
    const parts = partsArrayOf(clean);
    if (parts.length === 0) return undefined;
    // P2-2 / P2-3: O(P) single reverse pass — skip any oversized part (e.g.
    // `[functionResponse, "end", giant_text]` where the final part alone
    // exceeds budget) instead of breaking early, then reverse once to preserve
    // original part ordering.
    const keptRev: unknown[] = [];
    let used = 0;
    for (let i = parts.length - 1; i >= 0; i--) {
        const pt = v1PartTokens(parts[i]);
        if (used + pt > budget) continue;
        keptRev.push(parts[i]);
        used += pt;
    }
    if (keptRev.length === 0) return undefined;
    keptRev.reverse();
    return { ...clean, parts: keptRev };
}

export function truncateV1ContentsForBudget(
    contents: unknown,
    budget: number,
): V1TruncateResult {
    if (!Array.isArray(contents) || contents.length === 0) {
        const empty = Array.isArray(contents) ? (contents as Array<Record<string, unknown>>) : [];
        return { contents: empty, truncated: false, fits: true };
    }
    const all = contents as Array<Record<string, unknown>>;
    const total = all.reduce((s, c) => s + v1ContentTokens(c), 0);
    if (total <= budget) return { contents: all, truncated: false, fits: true };
    // First user instruction = the anchor (the original task to preserve).
    let anchorIdx = -1;
    for (let i = 0; i < all.length; i++) {
        if ((all[i] as { role?: unknown }).role === "user") { anchorIdx = i; break; }
    }
    const anchor = anchorIdx >= 0 ? all[anchorIdx] : undefined;
    const anchorTokens = anchor ? v1ContentTokens(anchor) : 0;
    if (anchor && anchorTokens > budget) {
        // P2-E: when the anchor alone exceeds the budget in a multi-turn
        // conversation, drop the oversized anchor and salvage the most recent
        // budget-fitting tail (keeping single-entry pathological payloads on
        // the #6457 C local-413 path).
        if (all.length > 1) {
            const salvage: Array<Record<string, unknown>> = [];
            let salvageTokens = 0;
            for (let i = all.length - 1; i > anchorIdx; i--) {
                const t = v1ContentTokens(all[i]);
                if (salvageTokens + t > budget) break;
                salvage.unshift(all[i]);
                salvageTokens += t;
            }
            while (salvage.length > 0 && hasFunctionResponsePart(salvage[0]!)) salvage.shift();
            if (salvage.length > 0) {
                return { contents: salvage, truncated: true, fits: true };
            }
            const last = all[all.length - 1]!;
            if ((last as { role?: unknown }).role === "user") {
                const salvaged = salvageTrailingPartsForBudget(last, budget);
                if (salvaged) {
                    return { contents: [salvaged], truncated: true, fits: true };
                }
            }
        }
        // Pathological: a single giant entry (or every entry) exceeds the budget.
        return { contents: [anchor], truncated: true, fits: false };
    }
    const tailBudget = budget - anchorTokens;
    // Most recent contiguous tail that fits: walk backwards from the end, stop
    // at the first entry that would push the running total over the budget.
    const tail: Array<Record<string, unknown>> = [];
    let tailTokens = 0;
    const start = anchorIdx >= 0 ? anchorIdx + 1 : 0;
    for (let i = all.length - 1; i >= start; i--) {
        const t = v1ContentTokens(all[i]);
        if (tailTokens + t > tailBudget) break;
        tail.unshift(all[i]);
        tailTokens += t;
    }
    // Role-alternation-safe at the join: the tail's first entry must not share
    // the anchor's role (Gemini rejects two consecutive same-role entries), and
    // must not begin with an orphaned functionResponse whose preceding model
    // functionCall was trimmed away.
    const lastEntry = all[all.length - 1];
    if (anchor) {
        while (tail.length > 0 && (tail[0] as { role?: unknown }).role === anchor.role) tail.shift();
    } else {
        while (tail.length > 0 && hasFunctionResponsePart(tail[0]!)) tail.shift();
    }
    // P2-4 / P2-D: if trimming the role collision dropped the trailing user
    // checkpoint instruction (including a mixed user turn carrying both an
    // orphaned functionResponse and trailing text instructions), strip any
    // orphaned functionResponse parts and preserve the remaining user text by
    // merging with the anchor (when both fit) or keeping it alone when it fits.
    if (
        anchor &&
        tail.length === 0 &&
        all.length - 1 > anchorIdx &&
        lastEntry !== undefined &&
        (lastEntry as { role?: unknown }).role === "user"
    ) {
        const cleanLast = hasFunctionResponsePart(lastEntry)
            ? stripOrphanedFunctionResponses(lastEntry)
            : lastEntry;
        if (cleanLast !== undefined) {
            const merged: Record<string, unknown> = {
                ...anchor,
                parts: [...partsArrayOf(anchor), ...partsArrayOf(cleanLast)],
            };
            if (v1ContentTokens(merged) <= budget) {
                return { contents: [merged], truncated: true, fits: true };
            }
            if (v1ContentTokens(cleanLast) <= budget) {
                return { contents: [cleanLast], truncated: true, fits: true };
            }
            // P2-3: when cleanLast carries multiple parts (e.g. a giant text
            // attachment plus a short trailing checkpoint instruction), salvage
            // the trailing part(s) that fit — merged with anchor if possible,
            // or standalone otherwise.
            const mergedPartBudget = budget - anchorTokens;
            if (mergedPartBudget > 0) {
                const tailPartsForMerge = salvageTrailingPartsForBudget(cleanLast, mergedPartBudget);
                if (tailPartsForMerge !== undefined) {
                    const mergedPartial: Record<string, unknown> = {
                        ...anchor,
                        parts: [...partsArrayOf(anchor), ...partsArrayOf(tailPartsForMerge)],
                    };
                    if (v1ContentTokens(mergedPartial) <= budget) {
                        return { contents: [mergedPartial], truncated: true, fits: true };
                    }
                }
            }
            const salvagedStandalone = salvageTrailingPartsForBudget(cleanLast, budget);
            if (salvagedStandalone !== undefined) {
                return { contents: [salvagedStandalone], truncated: true, fits: true };
            }
        }
    }
    const result = anchor ? [anchor, ...tail] : tail;
    const resultTokens = result.reduce((s, c) => s + v1ContentTokens(c), 0);
    return { contents: result, truncated: true, fits: resultTokens <= budget };
}

// #6963: a MAX_TOKENS-cut turn is continued by resending the SAME input plus a
// `continuationToken` — upstream binds the token to the exact bytes it saw on
// the minting leg and 400s any deviation ("pass the exact same input and
// conversation history as the initial request"). The token may ride the
// envelope meta, the inner request root, or inner.generationConfig, in
// camelCase or snake_case.
type V1Continuation = { location: "meta" | "inner" | "generationConfig"; key: string; value: string };

const CONTINUATION_TOKEN_KEYS = ["continuationToken", "continuation_token"] as const;

function readContinuationToken(obj: Record<string, unknown>): { key: string; value: string } | undefined {
    for (const key of CONTINUATION_TOKEN_KEYS) {
        const v = obj[key];
        if (typeof v === "string" && v.length > 0) return { key, value: v };
    }
    return undefined;
}

export function v1ContinuationTokenKey(token: string): string {
    return createHash("sha256").update(token).digest("hex").slice(0, 24);
}

// P2-3: match ONLY exact/prefixed continuation-token header names ending in
// `continuation_token` / `continuation-token` / `continuationtoken` — NEVER
// metadata/extension headers like `x-continuation-token-supported` or
// `x-continuation-token-expiry`.
const CONTINUATION_TOKEN_HEADER_EXACT_RE = /^(?:x-(?:[a-z0-9_-]+[-_])?)?continuation[_-]?token$/i;

/** P1-A / P2-3: extract a minted continuation token from HTTP response headers
 *  (e.g. `x-continuation-token`, `x-goog-continuation-token`, `continuation-token`)
 *  when upstream delivers tokens via headers rather than SSE/JSON body fields.
 *  Fails closed (`undefined`) if multiple matching headers disagree. */
export function extractContinuationTokenFromHeaders(
    headers: Headers | Record<string, string | string[] | undefined> | undefined,
): string | undefined {
    if (!headers) return undefined;
    let found: string | undefined;
    let conflict = false;
    const consider = (key: string, val: string): void => {
        if (!CONTINUATION_TOKEN_HEADER_EXACT_RE.test(key)) return;
        const trimmed = val.trim();
        if (trimmed.length === 0) return;
        if (found === undefined) {
            found = trimmed;
        } else if (found !== trimmed) {
            conflict = true;
        }
    };
    if (typeof (headers as Headers).forEach === "function" && typeof (headers as Headers).get === "function") {
        (headers as Headers).forEach((value, key) => consider(key, value));
        return conflict ? undefined : found;
    }
    for (const [key, raw] of Object.entries(headers as Record<string, string | string[] | undefined>)) {
        if (Array.isArray(raw)) {
            for (const item of raw) {
                if (typeof item === "string") consider(key, item);
            }
        } else if (typeof raw === "string") {
            consider(key, raw);
        }
    }
    return conflict ? undefined : found;
}

/** Extract a minted continuation token from an unwrapped GenerateContentResponse
 *  (or outer v1internal envelope) payload when present. */
export function extractContinuationTokenFromResponse(obj: unknown): string | undefined {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) return undefined;
    const rec = obj as Record<string, unknown>;
    const atRoot = readContinuationToken(rec);
    if (atRoot !== undefined) return atRoot.value;
    const inner = rec.response;
    if (inner && typeof inner === "object" && !Array.isArray(inner)) {
        const atInner = readContinuationToken(inner as Record<string, unknown>);
        if (atInner !== undefined) return atInner.value;
    }
    const target = (inner && typeof inner === "object" && !Array.isArray(inner) ? inner : rec) as Record<string, unknown>;
    if (Array.isArray(target.candidates)) {
        for (const cand of target.candidates) {
            if (cand && typeof cand === "object" && !Array.isArray(cand)) {
                const atCand = readContinuationToken(cand as Record<string, unknown>);
                if (atCand !== undefined) return atCand.value;
            }
        }
    }
    return undefined;
}

export function findV1Continuation(meta: Record<string, unknown>, inner: Record<string, unknown>): V1Continuation | undefined {
    const atMeta = readContinuationToken(meta);
    if (atMeta !== undefined) return { location: "meta", ...atMeta };
    const atInner = readContinuationToken(inner);
    if (atInner !== undefined) return { location: "inner", ...atInner };
    const gc = inner.generationConfig;
    if (gc && typeof gc === "object" && !Array.isArray(gc)) {
        const atGc = readContinuationToken(gc as Record<string, unknown>);
        if (atGc !== undefined) return { location: "generationConfig", ...atGc };
    }
    return undefined;
}

function canonicalizeJson(value: unknown): unknown {
    if (value === null || typeof value !== "object") return value;
    if (Array.isArray(value)) return value.map(canonicalizeJson);
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value as Record<string, unknown>).sort()) {
        const v = (value as Record<string, unknown>)[k];
        if (v !== undefined) out[k] = canonicalizeJson(v);
    }
    return out;
}

/** P1-8 / P1-H: stable fingerprint of ALL immutable client-supplied fields of
 *  the continuation input (`contents`, `systemInstruction`, `tools`,
 *  `toolConfig`, `safetySettings`, `sessionId`, `generationConfig` excluding
 *  continuation token and `maxOutputTokens`/`max_output_tokens`, etc.). Two
 *  requests differing in `temperature` / `thinkingConfig` / `tools` never
 *  collide on the same slot, while continuation legs differing only in token
 *  and output budget always hit. */
export function v1ContinuationRequestFingerprint(inner: Record<string, unknown>): string {
    const normalized: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(inner)) {
        if (k === "continuationToken" || k === "continuation_token") continue;
        if (k === "generationConfig" && v && typeof v === "object" && !Array.isArray(v)) {
            const gc: Record<string, unknown> = {};
            for (const [gk, gv] of Object.entries(v as Record<string, unknown>)) {
                if (
                    gk === "continuationToken" ||
                    gk === "continuation_token" ||
                    gk === "maxOutputTokens" ||
                    gk === "max_output_tokens"
                ) {
                    continue;
                }
                if (gv !== undefined) gc[gk] = gv;
            }
            if (Object.keys(gc).length > 0) normalized[k] = gc;
            continue;
        }
        if (v !== undefined) normalized[k] = v;
    }
    return createHash("sha256")
        .update(JSON.stringify(canonicalizeJson(normalized)))
        .digest("hex")
        .slice(0, 24);
}

// Rebuild the continuation leg's inner from the cached minting-leg egress inner:
// contents / systemInstruction / tools / sessionId / the rest of
// generationConfig stay byte-identical to what upstream minted the token for;
// only the client's fresh maxOutputTokens (accumulated across legs — upstream
// tells the client to pass a HIGHER value) and the token itself are spliced
// back. A token located in the envelope meta is not spliced here: the relay
// re-wraps with the incoming leg's own meta, which already carries it.
export function spliceV1ContinuationInner(
    cachedInner: Record<string, unknown>,
    incomingInner: Record<string, unknown>,
    cont: V1Continuation,
): Record<string, unknown> {
    const out: Record<string, unknown> = { ...cachedInner };
    const incomingGc = incomingInner.generationConfig;
    const incomingGen = incomingGc && typeof incomingGc === "object" && !Array.isArray(incomingGc)
        ? (incomingGc as Record<string, unknown>)
        : {};
    const cachedGc = out.generationConfig;
    const hasCachedGen = cachedGc !== undefined && typeof cachedGc === "object" && !Array.isArray(cachedGc);
    const mergedGen: Record<string, unknown> = hasCachedGen ? { ...(cachedGc as Record<string, unknown>) } : {};
    // A stale token from a previous leg may sit at ANY location in the cached
    // inner — strip every spelling at both spots before splicing the fresh one
    // back, so the replayed inner carries exactly one token (or none, when it
    // rides the envelope meta). A leftover token at another location is itself
    // a deviation upstream would 400.
    for (const key of CONTINUATION_TOKEN_KEYS) {
        delete out[key];
        delete mergedGen[key];
    }
    // P2-6: normalize budget spelling — when the incoming leg supplies either
    // camelCase or snake_case, clear the other alias first so the spliced
    // generationConfig never carries both `maxOutputTokens` and `max_output_tokens`.
    for (const key of ["maxOutputTokens", "max_output_tokens"] as const) {
        const v = incomingGen[key];
        if (typeof v === "number" && Number.isFinite(v) && v > 0) {
            delete mergedGen["maxOutputTokens"];
            delete mergedGen["max_output_tokens"];
            mergedGen[key] = v;
            break;
        }
    }
    if (cont.location === "generationConfig") mergedGen[cont.key] = cont.value;
    if (hasCachedGen || Object.keys(mergedGen).length > 0) out.generationConfig = mergedGen;
    if (cont.location === "inner") out[cont.key] = cont.value;
    return out;
}

// Inbound unwrap: pull the GenerateContentResponse out of `response`. No-op when
// not enveloped, so repeated application and non-v1 traffic pass through intact.
export function unwrapV1ResponseJson(json: string): string {
    try {
        const obj = JSON.parse(json) as unknown;
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
            const resp = (obj as Record<string, unknown>).response;
            if (resp && typeof resp === "object" && !Array.isArray(resp)) {
                return JSON.stringify(resp);
            }
        }
    } catch { /* not JSON */ }
    return json;
}

function isV1ResponseEnvelope(json: string): boolean {
    try {
        const obj = JSON.parse(json) as unknown;
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
            const resp = (obj as Record<string, unknown>).response;
            return resp !== undefined && typeof resp === "object" && !Array.isArray(resp);
        }
    } catch { /* not JSON */ }
    return false;
}

// Outbound wrap: bare GenerateContentResponse → envelope. Idempotent and
// pass-through for already-enveloped / non-JSON frames.
export function wrapV1ResponseJson(json: string): string {
    if (isV1ResponseEnvelope(json)) return json;
    try {
        const obj = JSON.parse(json) as unknown;
        if (obj && typeof obj === "object" && !Array.isArray(obj)) {
            const o = obj as Record<string, unknown>;
            // #6964: a top-level `error` frame is a gRPC-gateway stream error, NOT a
            // GenerateContentResponse — wrapping it in `response` hides the error from
            // the client (no top-level `error`, no `candidates`) and the whole turn dies
            // silently as a blank message. Pass it through in its native top-level shape.
            if ("error" in o && !("candidates" in o) && !("usageMetadata" in o)) return json;
            return JSON.stringify({ response: obj, traceId: "", metadata: {} });
        }
    } catch { /* not JSON */ }
    return json;
}

// Rewrite a single SSE frame's complete data payload: SSE joins multiple
// `data:` fields with newlines before dispatch. Only JSON objects needing an
// envelope change are touched; other payloads and non-data fields stay intact.
function mapDataPayload(frame: string, fn: (payload: string) => string): string {
    const lines = frame.split("\n");
    const data: string[] = [];
    let firstData = -1;
    for (let i = 0; i < lines.length; i++) {
        if (lines[i].startsWith("data:")) {
            if (firstData < 0) firstData = i;
            data.push(lines[i].charAt(5) === " " ? lines[i].slice(6) : lines[i].slice(5));
        }
    }
    if (firstData < 0) return frame;
    const payload = data.join("\n").trim();
    if (payload === "" || payload === "[DONE]") return frame;
    const mapped = fn(payload);
    if (mapped === payload) return frame;
    lines[firstData] = "data: " + mapped;
    return lines.filter((line, index) => index === firstData || !line.startsWith("data:")).join("\n");
}

export function unwrapV1SseFrame(frame: string): string {
    return mapDataPayload(frame, unwrapV1ResponseJson);
}

export function wrapV1SseFrame(frame: string): string {
    return mapDataPayload(frame, wrapV1ResponseJson);
}

// Inbound stream transform: unwrap each upstream v1internal frame (SSE) or the
// whole JSON body. Mode is decided by the first non-whitespace byte (`{` → one
// JSON document, otherwise SSE framed by blank lines), mirroring the google
// adapter's own heuristic. Pass-through when nothing is enveloped.
export function v1UnwrapStream(
    stream: ReadableStream<Uint8Array>,
    onContinuationToken?: (token: string) => void,
): ReadableStream<Uint8Array> {
    const decoder = new TextDecoder();
    const encoder = new TextEncoder();
    let buf = "";
    let mode: "unknown" | "sse" | "json" = "unknown";
    const observePayload = (payload: string) => {
        if (!onContinuationToken) return;
        try {
            const tok = extractContinuationTokenFromResponse(JSON.parse(payload));
            if (tok !== undefined) onContinuationToken(tok);
        } catch { /* ignore non-JSON */ }
    };
    const unwrapFrame = (frame: string): string => {
        if (!onContinuationToken) return unwrapV1SseFrame(frame);
        return mapDataPayload(frame, (payload) => {
            observePayload(payload);
            return unwrapV1ResponseJson(payload);
        });
    };
    const flushSse = (controller: TransformStreamDefaultController<Uint8Array>) => {
        let idx: number;
        while ((idx = buf.indexOf("\n\n")) >= 0) {
            const frame = buf.slice(0, idx);
            buf = buf.slice(idx + 2);
            controller.enqueue(encoder.encode(unwrapFrame(frame) + "\n\n"));
        }
    };
    return stream.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
            buf += decoder.decode(chunk, { stream: true });
            // #3331: CRLF-emitting upstreams would otherwise never produce a
            // `\n\n` boundary and every frame would hang in the buffer.
            buf = normalizeSseLineEndings(buf);
            if (mode === "unknown") {
                const lead = buf.replace(/^[\uFEFF\s]+/, "");
                if (lead.length > 0) mode = lead.startsWith("{") ? "json" : "sse";
            }
            if (mode === "sse") flushSse(controller);
        },
        flush(controller) {
            buf += decoder.decode();
            buf = finalizeSseLineEndings(buf);
            if (buf.trim().length === 0) return;
            if (mode === "json") {
                const trimmed = buf.trim();
                observePayload(trimmed);
                controller.enqueue(encoder.encode(unwrapV1ResponseJson(trimmed)));
            } else {
                controller.enqueue(encoder.encode(unwrapFrame(buf)));
            }
        },
    }));
}
