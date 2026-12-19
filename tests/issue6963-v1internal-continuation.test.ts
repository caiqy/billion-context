import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import test from "node:test";

process.env.NODE_ENV = "test";
// Uses SessionStore({ enabled: false }) (no egress op-log store); upstream #8898
// faults acp_flow placeholders when egressPlaneOn is true without a store.
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";

import { defaultConfig } from "acp-kernel";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { extractContinuationTokenFromHeaders, findV1Continuation, spliceV1ContinuationInner, v1ContinuationRequestFingerprint } from "../src/v1internal.ts";
import { getSession } from "../src/session.ts";
import { createGoogleAdapter } from "../src/loop/index.ts";

// #6963: Antigravity (CloudCode) continues a MAX_TOKENS-cut turn by resending
// the SAME input plus a continuationToken. Upstream binds the token to the
// exact inner bytes it saw on the minting leg and 400s any deviation — and
// bili's stateful pipeline (nudge / status line / ACP tag re-render / output
// clamp) mutated leg 2's outbound vs leg 1's. The fix replays the cached
// minting-leg egress inner, splicing back only the client's fresh
// maxOutputTokens and the token itself. These tests pin the splice helpers
// hermetically and the replay contract through the real proxy.

const CONV_ID = "3f9c1a6e-4b2d-4e8a-9c1f-2d5e8b7a6c4d";
const MODEL = "gemini-4-argon-high";

type Call = { path: string; raw: string };

function sse(data: unknown): string {
    return `data: ${JSON.stringify(data)}\n\n`;
}

function gcr(text: string, finishReason = "STOP"): Record<string, unknown> {
    return {
        candidates: [{ index: 0, content: { role: "model", parts: [{ text }] }, finishReason }],
        usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
    };
}

function envelope(resp: Record<string, unknown>): Record<string, unknown> {
    return { response: resp, traceId: "trace-xyz", metadata: {} };
}

function contents(tag: string): { role: string; parts: { text: string }[] }[] {
    const out: { role: string; parts: { text: string }[] }[] = [];
    for (let i = 0; i < 6; i++) {
        out.push({ role: i % 2 === 0 ? "user" : "model", parts: [{ text: `${tag} Turn ${i}: ` + "marker".repeat(40) }] });
    }
    return out;
}

function systemInstruction(convId?: string): Record<string, unknown> {
    const head = "<user_information>\nCurrent Date: 2026-10-14\nOperating System: Windows 11\n";
    const tail = convId ? `\nConversation ID: ${convId}\n</user_information>` : "\n</user_information>";
    return { parts: [{ text: head + tail }] };
}

type V1Opts = {
    convId?: string;
    requestType?: string;
    model?: string;
    tools?: boolean;
    contents?: { role: string; parts: { text: string }[] }[];
    maxOutputTokens?: number;
    requestId?: string;
    // Where the continuation token rides: envelope meta, inner root, or
    // inner.generationConfig — camelCase or snake_case.
    token?: { location: "meta" | "inner" | "generationConfig"; value: string; snake?: boolean };
};

function v1Request(opts: V1Opts): Record<string, unknown> {
    const inner: Record<string, unknown> = {
        contents: opts.contents ?? contents("A"),
        systemInstruction: systemInstruction(opts.convId),
        generationConfig: { maxOutputTokens: opts.maxOutputTokens ?? 4096 },
        sessionId: -3750763034362895579,
    };
    if (opts.tools) inner.tools = [];
    const key = opts.token?.snake ? "continuation_token" : "continuationToken";
    if (opts.token) {
        if (opts.token.location === "inner") inner[key] = opts.token.value;
        else if (opts.token.location === "generationConfig") (inner.generationConfig as Record<string, unknown>)[key] = opts.token.value;
    }
    const env: Record<string, unknown> = {
        project: "aicode-consumers",
        requestId: opts.requestId ?? `agent/${CONV_ID}`,
        model: opts.model ?? MODEL,
        userAgent: "antigravity",
        requestType: opts.requestType ?? "agent",
        request: inner,
    };
    if (opts.token?.location === "meta") env[key] = opts.token.value;
    return env;
}

function makeUpstream(calls: Call[]): http.Server {
    return http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const path = req.url ?? "";
            calls.push({ path, raw });
            if (path.includes(":streamGenerateContent") || path.includes(":generateContent")) {
                res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
                res.write(sse(envelope(gcr("hello from cloudcode"))));
                res.end();
            } else if (path.includes(":countTokens")) {
                res.writeHead(200, { "content-type": "application/json" });
                res.end(JSON.stringify(envelope({ totalTokens: 42 })));
            } else {
                res.writeHead(200, { "content-type": "application/json" });
                res.end(JSON.stringify({ userInfo: { uid: 1 } }));
            }
        });
    });
}

function startProxy(upstreamPort: number): Promise<http.Server> {
    _setStoreForTest(new SessionStore({ enabled: false }));
    setRegistryForTest({});
    return startServer({
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: { [`http://127.0.0.1:${upstreamPort}`]: { models: { [MODEL]: { context: 10_000 } } } },
        modelContextLimit: 10_000,
        kernelConfig: defaultConfig(10_000),
        compress: { injectTool: true, injectNudge: true },
        sessionHeader: "x-acp-session",
        log: false,
        debug: false,
        passthrough: false,
        autoUpdate: false,
        compat: { roles: {} },
        streamErrorShape: "protocol",
        passthroughSource: null,
        autoRestartOnUpdate: false,
        updateTag: "latest",
        advisoryCheck: false,
        releaseNotesCheck: false,
        mitm: { enabled: false, domains: [] },
    } as unknown as ProxyOptions);
}

async function drive(proxyPort: number, upstreamPort: number, path: string, body: unknown): Promise<{ status: number; text: string }> {
    const resp = await fetch(`http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
    });
    return { status: resp.status, text: await resp.text() };
}

function ssePayloads(text: string): unknown[] {
    const out: unknown[] = [];
    for (const chunk of text.split("\n\n")) {
        const line = chunk.split("\n").find((l) => l.startsWith("data:"));
        if (!line) continue;
        const payload = line.slice(5).trim();
        if (payload === "" || payload === "[DONE]") continue;
        try { out.push(JSON.parse(payload)); } catch { /* non-JSON keepalive */ }
    }
    return out;
}

// Strip exactly the two fields the replay is allowed to splice (the token and
// the client's fresh maxOutputTokens, either spelling) so the rest of the
// inner can be compared byte-for-byte.
function normalizeInner(inner: Record<string, unknown>): Record<string, unknown> {
    const c: Record<string, unknown> = { ...inner };
    const gc = c.generationConfig;
    if (gc && typeof gc === "object" && !Array.isArray(gc)) {
        const g = { ...(gc as Record<string, unknown>) };
        delete g.maxOutputTokens;
        delete g.max_output_tokens;
        delete g.continuationToken;
        delete g.continuation_token;
        c.generationConfig = Object.keys(g).length > 0 ? g : undefined;
        if (c.generationConfig === undefined) delete c.generationConfig;
    }
    delete c.continuationToken;
    delete c.continuation_token;
    return c;
}

// ---------------------------------------------------------------------------
// Splice helpers (hermetic)
// ---------------------------------------------------------------------------

test("findV1Continuation locates the token at meta / inner / generationConfig, camelCase + snake_case", () => {
    const meta = { project: "p", continuationToken: "t-meta" };
    const inner = { contents: [], generationConfig: { continuationToken: "t-gc" } };
    const found = findV1Continuation(meta, inner);
    assert.deepEqual(found, { location: "meta", key: "continuationToken", value: "t-meta" }, "meta wins over inner");

    const atInner = findV1Continuation({}, { continuation_token: "t-inner", generationConfig: { continuationToken: "t-gc" } });
    assert.deepEqual(atInner, { location: "inner", key: "continuation_token", value: "t-inner" }, "inner root wins over generationConfig, snake_case kept");

    const atGc = findV1Continuation({}, { generationConfig: { continuation_token: "t-gc" } });
    assert.deepEqual(atGc, { location: "generationConfig", key: "continuation_token", value: "t-gc" });

    assert.equal(findV1Continuation({}, { generationConfig: {} }), undefined, "no token anywhere");
    assert.equal(findV1Continuation({}, { generationConfig: { continuationToken: "" } }), undefined, "empty string is not a token");
    assert.equal(findV1Continuation({}, { generationConfig: { continuationToken: 42 } }), undefined, "non-string is not a token");
});

test("spliceV1ContinuationInner: generationConfig location splices token + raised maxOutputTokens, rest stays byte-identical", () => {
    const cached = {
        contents: [{ role: "user", parts: [{ text: "x" }] }],
        systemInstruction: { parts: [{ text: "sys" }] },
        tools: [{ name: "compress" }],
        sessionId: -3750763034362895579,
        generationConfig: { maxOutputTokens: 4096, temperature: 0.7 },
    };
    const incoming = {
        contents: [{ role: "user", parts: [{ text: "CHANGED" }] }],
        generationConfig: { maxOutputTokens: 8192, continuationToken: "tok-1" },
    };
    const out = spliceV1ContinuationInner(cached, incoming, { location: "generationConfig", key: "continuationToken", value: "tok-1" });
    const gc = out.generationConfig as Record<string, unknown>;
    assert.equal(gc.continuationToken, "tok-1");
    assert.equal(gc.maxOutputTokens, 8192, "client's raised budget wins");
    assert.equal(gc.temperature, 0.7, "other generationConfig fields preserved");
    assert.deepEqual(out.contents, cached.contents, "contents stay byte-identical to the minting leg");
    assert.deepEqual(out.tools, cached.tools, "tools stay byte-identical to the minting leg");
    assert.equal(out.sessionId, cached.sessionId);
});

test("spliceV1ContinuationInner: inner-root location splices at the root, not into generationConfig", () => {
    const cached = { contents: [], generationConfig: { maxOutputTokens: 4096 } };
    const out = spliceV1ContinuationInner(cached, { generationConfig: { maxOutputTokens: 9999, continuationToken: "t" } }, { location: "inner", key: "continuationToken", value: "t" });
    const gc = out.generationConfig as Record<string, unknown>;
    assert.equal(out.continuationToken, "t");
    assert.equal(gc.continuationToken, undefined, "token must not leak into generationConfig");
    assert.equal(gc.maxOutputTokens, 9999);
});

test("spliceV1ContinuationInner: meta location leaves the inner untouched (relay re-wraps with the incoming meta)", () => {
    const cached = { contents: [{ role: "user", parts: [{ text: "x" }] }], generationConfig: { maxOutputTokens: 4096 } };
    const out = spliceV1ContinuationInner(cached, { generationConfig: { maxOutputTokens: 2048 } }, { location: "meta", key: "continuationToken", value: "t" });
    const gc = out.generationConfig as Record<string, unknown>;
    assert.equal(out.continuationToken, undefined);
    assert.equal(gc.continuationToken, undefined);
    assert.equal(gc.max_output_tokens, undefined);
    assert.equal(gc.maxOutputTokens, 2048, "raised budget still spliced");
    assert.deepEqual(out.contents, cached.contents);
});

test("spliceV1ContinuationInner: non-finite maxOutputTokens keeps the cached value", () => {
    const cached = { generationConfig: { maxOutputTokens: 4096 } };
    const out = spliceV1ContinuationInner(cached, { generationConfig: { maxOutputTokens: "huge", continuationToken: "t" } }, { location: "generationConfig", key: "continuationToken", value: "t" });
    assert.equal((out.generationConfig as Record<string, unknown>).maxOutputTokens, 4096, "string budget is ignored, cached value kept");
    const out2 = spliceV1ContinuationInner(cached, { generationConfig: { continuationToken: "t" } }, { location: "generationConfig", key: "continuationToken", value: "t" });
    assert.equal((out2.generationConfig as Record<string, unknown>).maxOutputTokens, 4096, "absent budget keeps the cached value");
});

// ---------------------------------------------------------------------------
// Replay contract through the real proxy
// ---------------------------------------------------------------------------

test("#6963 A: a continuation leg replays the minting leg's egress inner byte-identical", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        // Leg 1: the minting turn (MAX_TOKENS-cut in production; a plain turn
        // here is enough to mint the cache).
        const leg1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: CONV_ID, tools: true }));
        assert.equal(leg1.status, 200, `leg 1 must succeed, got HTTP ${leg1.status}: ${leg1.text.slice(0, 300)}`);

        // Leg 2: the client resends the SAME inbound plus the token, with a
        // raised maxOutputTokens (accumulated across legs) and a fresh
        // requestId (the envelope meta differs per leg by design).
        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, requestId: `agent/${CONV_ID}/2`, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-abc" } }));
        assert.equal(leg2.status, 200, `leg 2 must succeed, got HTTP ${leg2.status}: ${leg2.text.slice(0, 300)}`);
        assert.match(leg2.text, /hello from cloudcode/);

        const env1 = JSON.parse(calls[0].raw) as Record<string, unknown>;
        const env2 = JSON.parse(calls[1].raw) as Record<string, unknown>;
        const inner1 = env1.request as Record<string, unknown>;
        const inner2 = env2.request as Record<string, unknown>;

        // The spliced fields carry leg 2's fresh values.
        const gc2 = inner2.generationConfig as Record<string, unknown>;
        assert.equal(gc2.continuationToken, "tok-abc", "token spliced back into generationConfig");
        assert.equal(gc2.maxOutputTokens, 8192, "client's raised budget reaches upstream");

        // Everything else is byte-identical to the minting leg's egress inner
        // — re-running the stateful pipeline (nudge / status line / ACP tag
        // re-render / clamp) would have mutated it and upstream 400s the leg.
        assert.deepEqual(normalizeInner(inner2), normalizeInner(inner1), "egress inner must equal the minting leg's egress inner modulo the spliced fields");

        // The envelope is re-wrapped from leg 2's OWN meta (fresh requestId),
        // not the cached leg-1 meta.
        assert.equal(env2.requestId, `agent/${CONV_ID}/2`, "egress envelope carries the incoming leg's meta");
        assert.equal(env2.project, "aicode-consumers");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 B: a continuation leg without a prior egress falls back to the full pipeline", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        // Fresh conversation: the token arrives before any minting leg was
        // egressed (client-side restart / first leg after a bili restart).
        // The pipeline must still run — no crash, upstream gets a processed
        // body (compress tool injected).
        const leg = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: "aaaa1111-2222-3333-4444-555566667777", tools: true, token: { location: "generationConfig", value: "tok-orphan" } }));
        assert.equal(leg.status, 200, `orphan continuation leg must not crash the pipeline, got HTTP ${leg.status}: ${leg.text.slice(0, 300)}`);
        const inner = (JSON.parse(calls[0].raw) as Record<string, unknown>).request as Record<string, unknown>;
        assert.ok(Array.isArray(inner.tools) && (inner.tools as unknown[]).length >= 1, "fallback leg enters the pipeline (compress tool injected)");
        assert.equal((inner.generationConfig as Record<string, unknown>).continuationToken, "tok-orphan", "token forwarded on the fallback path");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 C: countTokens egress does not clobber the continuation cache", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        // Leg 1 mints the cache with contents tagged "A".
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: CONV_ID, tools: true, contents: contents("A") }));
        // A countTokens side request with DIFFERENT contents ("B") must not
        // overwrite the cache — it never mints continuation tokens.
        const ct = await drive(proxyPort, upstreamPort, "/v1internal:countTokens", v1Request({ convId: CONV_ID, tools: true, contents: contents("B") }));
        assert.equal(ct.status, 200, `countTokens must succeed, got HTTP ${ct.status}: ${ct.text.slice(0, 300)}`);
        // Leg 2 continues: the replay must be leg 1's inner (contents "A"),
        // not the countTokens inner (contents "B").
        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, contents: contents("A"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-c" } }));
        assert.equal(leg2.status, 200);
        const inner2 = (JSON.parse(calls[2].raw) as Record<string, unknown>).request as Record<string, unknown>;
        const inner1 = (JSON.parse(calls[0].raw) as Record<string, unknown>).request as Record<string, unknown>;
        assert.deepEqual(inner2.contents, inner1.contents, "replay must be the minting leg's inner, not the countTokens inner");
        assert.match(JSON.stringify(inner2.contents), /A Turn 0/, "contents are the minting leg's, not the countTokens leg's");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 D: a token at the inner root or the envelope meta is honored on replay", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        // Mint with a plain turn.
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: CONV_ID, tools: true }));
        // Leg 2a: token at the inner root.
        const leg2a = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, requestId: `agent/${CONV_ID}/2a`, token: { location: "inner", value: "tok-root" } }));
        assert.equal(leg2a.status, 200);
        const env2a = JSON.parse(calls[1].raw) as Record<string, unknown>;
        const inner2a = env2a.request as Record<string, unknown>;
        assert.equal(inner2a.continuationToken, "tok-root", "token spliced back at the inner root");
        assert.equal((inner2a.generationConfig as Record<string, unknown>).continuationToken, undefined, "token must not leak into generationConfig");
        assert.deepEqual(normalizeInner(inner2a), normalizeInner((JSON.parse(calls[0].raw) as Record<string, unknown>).request as Record<string, unknown>));

        // Leg 2b: token in the envelope meta — the inner stays token-free and
        // the relay re-wraps with leg 2b's own meta, which carries it.
        const leg2b = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, requestId: `agent/${CONV_ID}/2b`, token: { location: "meta", value: "tok-meta" } }));
        assert.equal(leg2b.status, 200);
        const env2b = JSON.parse(calls[2].raw) as Record<string, unknown>;
        const inner2b = env2b.request as Record<string, unknown>;
        assert.equal(env2b.continuationToken, "tok-meta", "envelope meta carries the incoming leg's token");
        assert.equal(inner2b.continuationToken, undefined, "inner root stays token-free");
        assert.equal((inner2b.generationConfig as Record<string, unknown>).continuationToken, undefined, "generationConfig stays token-free");
        assert.deepEqual(normalizeInner(inner2b), normalizeInner((JSON.parse(calls[0].raw) as Record<string, unknown>).request as Record<string, unknown>));
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 E: the replayed leg streams its response back enveloped", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: CONV_ID, tools: true }));
        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-e" } }));
        assert.equal(leg2.status, 200);
        const frames = ssePayloads(leg2.text);
        assert.ok(frames.length >= 1, `expected at least one SSE frame, got: ${leg2.text.slice(0, 300)}`);
        for (const f of frames) {
            assert.ok((f as Record<string, unknown>).response !== undefined, "client frame re-wrapped in {response}");
        }
        assert.match(leg2.text, /hello from cloudcode/);
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 F (P1-8): interleaved request B in same session does NOT clobber request A's continuation cache", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const contentsA = [{ role: "user", parts: [{ text: "REQ-A task payload" }] }];
        const contentsB = [{ role: "user", parts: [{ text: "REQ-B different payload" }] }];
        assert.equal((await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, contents: contentsA }))).status, 200);
        assert.equal((await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, contents: contentsB }))).status, 200);

        const leg2A = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, contents: contentsA, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-a" } }));
        assert.equal(leg2A.status, 200);
        const innerA1 = (JSON.parse(calls[0]!.raw) as { request: Record<string, unknown> }).request;
        const innerA2 = (JSON.parse(calls[2]!.raw) as { request: Record<string, unknown> }).request;
        assert.deepEqual(normalizeInner(innerA2), normalizeInner(innerA1), "continuation of A must replay A's egress inner, not B's");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 G (P1-8 & P2-6): leg 1 preserves continuationToken and leg 2 replay still intercepts proxy tools", async () => {
    const calls: Call[] = [];
    let callIdx = 0;
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            calls.push({ path: req.url ?? "", raw: Buffer.concat(chunks).toString("utf8") });
            const idx = callIdx++;
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            if (idx === 0) {
                // Leg 1: cut at MAX_TOKENS with continuationToken on terminal frame.
                res.write(sse(envelope({ candidates: [{ content: { role: "model", parts: [{ text: "partial..." }] } }] })));
                res.write(sse(envelope({ candidates: [{ finishReason: "MAX_TOKENS" }], continuationToken: "tok-roundtrip-1" })));
            } else if (idx === 1) {
                // Leg 2 continuation: model emits proxy tool call `acp_status`.
                res.write(sse(envelope({
                    candidates: [{
                        content: { role: "model", parts: [{ functionCall: { id: "call_st_1", name: "acp_status", args: {} } }] },
                        finishReason: "STOP",
                    }],
                })));
            } else {
                // Re-request after proxy executes acp_status.
                res.write(sse(envelope(gcr("final answer after proxy tool"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const leg1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true }));
        assert.equal(leg1.status, 200);
        assert.match(leg1.text, /tok-roundtrip-1/, "P2-6: continuationToken on terminal frame must survive compress loop");

        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: CONV_ID, tools: true, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-roundtrip-1" } }));
        assert.equal(leg2.status, 200);
        assert.equal(calls.length, 3, "leg 2 continuation must intercept acp_status and perform loop re-request");
        assert.doesNotMatch(leg2.text, /"functionCall":\{"name":"acp_status"/, "proxy tool call must NOT leak to client on continuation leg");
        assert.match(leg2.text, /final answer after proxy tool/);
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 H (P2-6): spliceV1ContinuationInner normalizes budget aliases and adapter preserves 429 error frame", async () => {
    const spliced = spliceV1ContinuationInner(
        { contents: [], generationConfig: { maxOutputTokens: 4096 } },
        { contents: [], generationConfig: { max_output_tokens: 16384 } },
        { location: "generationConfig", key: "continuation_token", value: "tok-alias" },
    );
    const gc = spliced.generationConfig as Record<string, unknown>;
    assert.equal(gc.max_output_tokens, 16384);
    assert.equal(gc.maxOutputTokens, undefined, "must not leave both maxOutputTokens and max_output_tokens");

    const adapter = createGoogleAdapter(
        { contents: [{ role: "user", parts: [{ text: "hi" }] }], model: "gemini-4-neon-xhigh", stream: true },
        undefined,
        undefined,
        "gemini-4-neon-xhigh",
    );
    const errFrame = `data: ${JSON.stringify({ error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "quota exceeded" } })}\n\n`;
    const events = [];
    for await (const ev of adapter.parseStream(new Response(errFrame, { status: 200 }).body!, 1)) events.push(ev);
    const errEv = events.find((e) => e.kind === "error") as { kind: "error"; message: string; rawChunk?: Buffer } | undefined;
    assert.ok(errEv?.rawChunk, "adapter error event must preserve raw upstream error chunk");
    const parsedErr = JSON.parse(errEv!.rawChunk!.toString("utf8").replace(/^data:\s*/, "").trim()) as { error: { code: number; status: string } };
    assert.equal(parsedErr.error.code, 429);
    assert.equal(parsedErr.error.status, "RESOURCE_EXHAUSTED");
});

test("#6963 I (P1-H): fingerprint isolates generationConfig/tools while ignoring token & maxOutputTokens", () => {
    const base = {
        contents: [{ role: "user", parts: [{ text: "same prompt" }] }],
        systemInstruction: { parts: [{ text: "sys" }] },
        generationConfig: { temperature: 0.2, maxOutputTokens: 4096 },
        tools: [{ functionDeclarations: [{ name: "a" }] }],
    };
    const sameLeg2 = {
        ...base,
        continuationToken: "tok-1",
        generationConfig: { temperature: 0.2, max_output_tokens: 16384, continuation_token: "tok-gc" },
    };
    const diffTemp = {
        ...base,
        generationConfig: { temperature: 0.9, maxOutputTokens: 4096 },
    };
    const diffTools = {
        ...base,
        tools: [{ functionDeclarations: [{ name: "b" }] }],
    };
    assert.equal(
        v1ContinuationRequestFingerprint(base),
        v1ContinuationRequestFingerprint(sameLeg2),
        "continuation leg differing only in token & maxOutputTokens must match fingerprint",
    );
    assert.notEqual(
        v1ContinuationRequestFingerprint(base),
        v1ContinuationRequestFingerprint(diffTemp),
        "different temperature must NOT share continuation replay cache slot",
    );
    assert.notEqual(
        v1ContinuationRequestFingerprint(base),
        v1ContinuationRequestFingerprint(diffTools),
        "different tools must NOT share continuation replay cache slot",
    );
});

test("#6963 J (P1-H): round-2 tool re-request commits fresh replay cache for subsequent tok-2 leg", async () => {
    const calls: Call[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const idx = calls.length;
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (idx === 0) {
                res.write(sse(envelope({ ...gcr("part-1", "MAX_TOKENS"), continuationToken: "tok-r1" })));
            } else if (idx === 1) {
                res.write(sse(envelope({
                    candidates: [{
                        content: { role: "model", parts: [{ functionCall: { id: "call_st_2", name: "acp_status", args: {} } }] },
                        finishReason: "STOP",
                    }],
                })));
            } else if (idx === 2) {
                res.write(sse(envelope({ ...gcr("part-2", "MAX_TOKENS"), continuationToken: "tok-r2" })));
            } else {
                res.write(sse(envelope(gcr("part-3-done"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const convId = "99887766-1111-4222-8333-444455556666";
        const leg1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId, tools: true }));
        assert.equal(leg1.status, 200);
        assert.match(leg1.text, /tok-r1/);

        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId, tools: true, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-r1" } }));
        assert.equal(leg2.status, 200);
        assert.match(leg2.text, /tok-r2/, "round-2 MAX_TOKENS continuationToken must reach client");

        const leg3 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId, tools: true, maxOutputTokens: 16384, token: { location: "generationConfig", value: "tok-r2" } }));
        assert.equal(leg3.status, 200);
        assert.match(leg3.text, /part-3-done/);
        assert.equal(calls.length, 4);
        const round2Sent = JSON.parse(calls[2]!.raw).request as { contents: unknown[] };
        const leg3Sent = JSON.parse(calls[3]!.raw).request as { contents: unknown[]; generationConfig?: Record<string, unknown> };
        assert.deepEqual(
            leg3Sent.contents,
            round2Sent.contents,
            "P1-H: Leg 3 (tok-r2) must replay the exact round-2 post-tool contents, NOT stale Leg 1",
        );
        assert.equal(leg3Sent.generationConfig?.continuationToken, "tok-r2");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 K (P1-H): blind empty-EOF retry on a continuation leg preserves continuationToken", async () => {
    const calls: Call[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const idx = calls.length;
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (idx === 0) {
                res.write(sse(envelope({ ...gcr("leg1", "MAX_TOKENS"), continuationToken: "tok-retry-keep" })));
            } else if (idx === 1) {
                // Silent empty EOF triggers blind truncation retry
            } else {
                res.write(sse(envelope(gcr("leg2-recovered"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const convId = "88776655-1111-4222-8333-444455556666";
        const leg1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId, tools: true }));
        assert.equal(leg1.status, 200);

        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId, tools: true, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-retry-keep" } }));
        assert.equal(leg2.status, 200);
        assert.match(leg2.text, /leg2-recovered/);
        assert.equal(calls.length, 3, "leg 2 empty EOF triggers 1 blind retry");
        const retryBody = JSON.parse(calls[2]!.raw).request as { generationConfig?: Record<string, unknown> };
        assert.equal(
            retryBody.generationConfig?.continuationToken,
            "tok-retry-keep",
            "P1-H: blind truncation retry on round 1 must NOT strip continuationToken",
        );
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 L (P1-I): terminalExtra never leaks round-1 continuationToken across tool rounds AND 429 error frame never triggers blind retry", async () => {
    const calls: Call[] = [];
    let mode: "leak" | "rate429" = "leak";
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const idx = calls.length;
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (mode === "leak") {
                if (idx === 0) {
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ functionCall: { id: "call_st_leak", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                        continuationToken: "tok-stale-round1",
                    })));
                } else {
                    res.write(sse(envelope(gcr("clean-round2-stop"))));
                }
            } else {
                res.write(`data: ${JSON.stringify({ error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "quota hit" } })}\n\n`);
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const rLeak = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: "77665544-1111-4222-8333-444455556666", tools: true }));
        assert.equal(rLeak.status, 200);
        assert.match(rLeak.text, /clean-round2-stop/);
        assert.doesNotMatch(rLeak.text, /tok-stale-round1/, "P1-I: round-1 continuationToken must NOT leak into round-2 completion");

        mode = "rate429";
        const callsBefore429 = calls.length;
        const r429 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: "66554433-1111-4222-8333-444455556666", tools: true }));
        assert.equal(r429.status, 200);
        assert.equal(calls.length - callsBefore429, 1, "P1-I: structured 429 SSE error frame must NOT trigger blind truncation retry");
        assert.match(r429.text, /RESOURCE_EXHAUSTED/, "original 429 RESOURCE_EXHAUSTED frame must reach client verbatim");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 M (P1-5): multi-hop continuation tool chain (T1+SIGT1 -> tokA -> T2+SIGT2 -> tokB -> leg 3) preserves complete loop history", async () => {
    const calls: Call[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const idx = calls.length;
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (idx === 0) {
                // Leg 1 round 1: signed proxy tool T1.
                res.write(sse(envelope({
                    candidates: [{
                        content: {
                            role: "model",
                            parts: [
                                { thought: true, text: "thinking-1", thoughtSignature: "SIG-T1" },
                                { functionCall: { id: "call_t1", name: "acp_status", args: {} }, thoughtSignature: "SIG-T1" },
                            ],
                        },
                        finishReason: "STOP",
                    }],
                })));
            } else if (idx === 1) {
                // Leg 1 round 2: MAX_TOKENS minting tokA.
                res.write(sse(envelope({ ...gcr("part-a", "MAX_TOKENS"), continuationToken: "tok-hop-A" })));
            } else if (idx === 2) {
                // Leg 2 round 1 (carrying tokA): signed proxy tool T2.
                res.write(sse(envelope({
                    candidates: [{
                        content: {
                            role: "model",
                            parts: [
                                { thought: true, text: "thinking-2", thoughtSignature: "SIG-T2" },
                                { functionCall: { id: "call_t2", name: "acp_status", args: {} }, thoughtSignature: "SIG-T2" },
                            ],
                        },
                        finishReason: "STOP",
                    }],
                })));
            } else if (idx === 3) {
                // Leg 2 round 2: MAX_TOKENS minting tokB.
                res.write(sse(envelope({ ...gcr("part-b", "MAX_TOKENS"), continuationToken: "tok-hop-B" })));
            } else {
                // Leg 3 (carrying tokB): final STOP.
                res.write(sse(envelope(gcr("final-done"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const conv = "55443322-1111-4222-8333-444455556666";
    try {
        const leg1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, requestId: `agent/${conv}/1` }));
        assert.equal(leg1.status, 200);
        assert.match(leg1.text, /tok-hop-A/);

        const leg2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, requestId: `agent/${conv}/2`, maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-hop-A" } }));
        assert.equal(leg2.status, 200);
        assert.match(leg2.text, /tok-hop-B/);

        const leg3 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, requestId: `agent/${conv}/3`, maxOutputTokens: 16384, token: { location: "generationConfig", value: "tok-hop-B" } }));
        assert.equal(leg3.status, 200);
        assert.match(leg3.text, /final-done/);

        assert.equal(calls.length, 5);
        // Leg 2 round 2 (calls[3]) and Leg 3 replay (calls[4]) must BOTH retain SIG-T1 + T1 AND SIG-T2 + T2.
        const leg2Round2Raw = calls[3]!.raw;
        const leg3Raw = calls[4]!.raw;
        for (const [label, body] of [["leg2-round2", leg2Round2Raw], ["leg3-replay", leg3Raw]] as const) {
            assert.match(body, /SIG-T1/, `${label} must retain SIG-T1 from hop 1`);
            assert.match(body, /call_t1/, `${label} must retain T1 call from hop 1`);
            assert.match(body, /SIG-T2/, `${label} must retain SIG-T2 from hop 2`);
            assert.match(body, /call_t2/, `${label} must retain T2 call from hop 2`);
        }
        const leg3Inner = JSON.parse(leg3Raw).request as { contents: unknown[]; generationConfig?: Record<string, unknown> };
        const leg2R2Inner = JSON.parse(leg2Round2Raw).request as { contents: unknown[] };
        assert.deepEqual(leg3Inner.contents, leg2R2Inner.contents, "leg 3 replay must match leg 2 round 2 contents verbatim");
        assert.equal(leg3Inner.generationConfig?.continuationToken, "tok-hop-B");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 N (P1-6): token-keyed cache isolates same-fingerprint STOP/concurrent requests and rejects mismatched fingerprints", async () => {
    const calls: Call[] = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const idx = calls.length;
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (idx === 0) {
                // Request A round 1: executes acp_status -> rebuilds round 2 (3+ contents).
                res.write(sse(envelope({
                    candidates: [{
                        content: { role: "model", parts: [{ functionCall: { id: "call_iso_a", name: "acp_status", args: {} } }] },
                        finishReason: "STOP",
                    }],
                })));
            } else if (idx === 1) {
                // Request A round 2: mints tokC against the expanded tool-round body.
                res.write(sse(envelope({ ...gcr("req-a-cut", "MAX_TOKENS"), continuationToken: "tok-iso-C" })));
            } else if (idx === 2) {
                // Interleaved Request B with IDENTICAL fingerprint returns plain STOP (no token!).
                res.write(sse(envelope(gcr("req-b-plain-stop"))));
            } else if (idx === 3) {
                // Interleaved Request C with IDENTICAL fingerprint mints a different token tokD (1-round body).
                res.write(sse(envelope({ ...gcr("req-c-cut", "MAX_TOKENS"), continuationToken: "tok-iso-D" })));
            } else {
                res.write(sse(envelope(gcr("replay-ok"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const conv = "44332211-1111-4222-8333-444455556666";
    try {
        const sameBody = () => v1Request({ convId: conv, tools: true, contents: contents("ISO") });
        // 1. Request A mints tok-iso-C after proxy tool round.
        const rA = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
        assert.equal(rA.status, 200);
        assert.match(rA.text, /tok-iso-C/);

        // 2. Request B (identical fp) finishes with plain STOP — must NOT clobber tok-iso-C.
        const rB = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
        assert.equal(rB.status, 200);

        // 3. Request C (identical fp) mints tok-iso-D on round 1 — must NOT clobber tok-iso-C.
        const rC = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
        assert.equal(rC.status, 200);
        assert.match(rC.text, /tok-iso-D/);

        // 4. Replay tok-iso-C: must hit Request A's exact tool-round body (calls[1]), NOT Request B/C's shorter body!
        const rReplayC = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("ISO"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-iso-C" } }));
        assert.equal(rReplayC.status, 200);
        const aRound2Inner = JSON.parse(calls[1]!.raw).request as { contents: unknown[] };
        const replayCInner = JSON.parse(calls[4]!.raw).request as { contents: unknown[]; generationConfig?: Record<string, unknown> };
        assert.deepEqual(replayCInner.contents, aRound2Inner.contents, "P1-6: tok-iso-C must replay Request A's exact tool-round contents despite same-fp STOP and tok-iso-D");
        assert.equal(replayCInner.generationConfig?.continuationToken, "tok-iso-C");

        // 5. Replay tok-iso-D: must hit Request C's exact round-1 body (calls[3]).
        const rReplayD = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("ISO"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-iso-D" } }));
        assert.equal(rReplayD.status, 200);
        const cRound1Inner = JSON.parse(calls[3]!.raw).request as { contents: unknown[] };
        const replayDInner = JSON.parse(calls[5]!.raw).request as { contents: unknown[]; generationConfig?: Record<string, unknown> };
        assert.deepEqual(replayDInner.contents, cRound1Inner.contents, "P1-6: tok-iso-D must replay Request C's own round-1 contents");
        assert.notDeepEqual(replayDInner.contents, replayCInner.contents);

        // 6. Mismatched fingerprint carrying tok-iso-C must NOT replay Request A's body (secondary fp guard).
        const rMismatch = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("DIFFERENT"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-iso-C" } }));
        assert.equal(rMismatch.status, 200);
        const mismatchInner = JSON.parse(calls[6]!.raw).request as { contents: unknown[] };
        assert.match(JSON.stringify(mismatchInner.contents), /DIFFERENT Turn 0/, "mismatched fp with tok-iso-C must fall back to full pipeline instead of leaking Request A's contents");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("#6963 R4 P1-1: evicted continuationToken NEVER falls back to another same-fp request's tools/signatures, and LRU read hit keeps active token resident", async () => {
    const calls: Call[] = [];
    let phase: "mint-ev0" | "mint-fill" | "replay-ev0" | "evict-all" | "replay-evicted" = "mint-ev0";
    let ev0Round = 0;
    let fillSeq = 0;
    let lastFillRound = 0;
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            calls.push({ path: req.url ?? "", raw });
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (phase === "mint-ev0") {
                if (ev0Round === 0) {
                    ev0Round = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "plan-ev0", thoughtSignature: "SIG-EV0" }, { functionCall: { id: "call_ev0", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    res.write(sse(envelope({ ...gcr("ev0-cut", "MAX_TOKENS"), continuationToken: "tok-lru-0" })));
                }
            } else if (phase === "mint-fill" || phase === "evict-all") {
                const idx = ++fillSeq;
                if (idx === 33 && lastFillRound === 0) {
                    // Make the latest entry carry a distinct signature SIG-EV33 so any cross-talk is unmistakably detectable.
                    lastFillRound = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "plan-ev33", thoughtSignature: "SIG-EV33" }, { functionCall: { id: "call_ev33", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    res.write(sse(envelope({ ...gcr(`fill-${idx}`, "MAX_TOKENS"), continuationToken: `tok-lru-${idx}` })));
                }
            } else {
                res.write(sse(envelope(gcr("replay-done"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    const conv = "55443322-1111-4222-8333-444455556666";
    try {
        const sameBody = () => v1Request({ convId: conv, tools: true, contents: contents("LRU") });
        // 1. Mint tok-lru-0 with SIG-EV0 tool round.
        const r0 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
        assert.equal(r0.status, 200);
        assert.match(r0.text, /tok-lru-0/);

        // 2. Mint 20 newer same-fp tokens (under 32 cap), then touch tok-lru-0 (LRU refresh!).
        phase = "mint-fill";
        for (let i = 0; i < 20; i++) {
            const r = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
            assert.equal(r.status, 200);
        }
        phase = "replay-ev0";
        const touchCallIdx = calls.length;
        const rTouch = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("LRU"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-lru-0" } }));
        assert.equal(rTouch.status, 200);
        assert.match(calls[touchCallIdx]!.raw, /SIG-EV0/, "tok-lru-0 must still be resident and replay SIG-EV0");

        // 3. Mint 15 more tokens (total 35 since mint, but only 15 since LRU touch -> tok-lru-0 MUST STILL HIT!).
        phase = "mint-fill";
        for (let i = 0; i < 15; i++) {
            const r = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
            assert.equal(r.status, 200);
        }
        phase = "replay-ev0";
        const afterLruCallIdx = calls.length;
        const rAfterLru = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("LRU"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-lru-0" } }));
        assert.equal(rAfterLru.status, 200);
        assert.match(calls[afterLruCallIdx]!.raw, /SIG-EV0/, "LRU touch must keep tok-lru-0 resident past 32 total writes");

        // 4. Now evict tok-lru-0 completely with 33 untouched same-fp tokens (including SIG-EV33).
        phase = "evict-all";
        for (let i = 0; i < 33; i++) {
            const r = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", sameBody());
            assert.equal(r.status, 200);
        }
        // 5. Replay evicted tok-lru-0: MUST fall through to full pipeline and NEVER cross-talk SIG-EV33!
        phase = "replay-evicted";
        const evictedCallIdx = calls.length;
        const rEvicted = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("LRU"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-lru-0" } }));
        assert.equal(rEvicted.status, 200);
        assert.doesNotMatch(calls[evictedCallIdx]!.raw, /SIG-EV33/, "evicted tok-lru-0 must NEVER fall back to byFp and cross-talk SIG-EV33");
        assert.doesNotMatch(calls[evictedCallIdx]!.raw, /SIG-EV0/, "evicted tok-lru-0 must miss cache cleanly and run full pipeline");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("R5 P1-A: 70+ distinct fingerprints NEVER re-open blind byFp cross-talk, and header-only continuation tokens isolate per-request tool histories", async () => {
    const calls: Call[] = [];
    let phase: "mint-ev0" | "evict-same-fp" | "distinct-fps" | "unrelated-stop" | "replay-ev0" | "hdr-1" | "hdr-2" | "hdr-replay" = "mint-ev0";
    let stepRound = 0;
    let tokSeq = 0;
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            calls.push({ path: req.url ?? "", raw });
            if (phase === "mint-ev0") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                if (stepRound === 0) {
                    stepRound = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "plan-e0", thoughtSignature: "SIG-E0" }, { functionCall: { id: "call_e0", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    stepRound = 0;
                    res.write(sse(envelope({ ...gcr("e0-cut", "MAX_TOKENS"), continuationToken: "tok-65-ev0" })));
                }
            } else if (phase === "evict-same-fp" || phase === "distinct-fps") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                res.write(sse(envelope({ ...gcr(`fill-${++tokSeq}`, "MAX_TOKENS"), continuationToken: `tok-65-${tokSeq}` })));
            } else if (phase === "unrelated-stop") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                if (stepRound === 0) {
                    stepRound = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "plan-unrelated", thoughtSignature: "SIG-UNRELATED" }, { functionCall: { id: "call_unrel", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    stepRound = 0;
                    res.write(sse(envelope(gcr("unrelated-stop-done", "STOP"))));
                }
            } else if (phase === "hdr-1" || phase === "hdr-2") {
                const isFirst = phase === "hdr-1";
                const sig = isFirst ? "SIG-HDR1" : "SIG-HDR2";
                const callId = isFirst ? "call_hdr1" : "call_hdr2";
                const hdrTok = isFirst ? "tok-hdr-1" : "tok-hdr-2";
                if (stepRound === 0) {
                    stepRound = 1;
                    res.writeHead(200, { "content-type": "text/event-stream" });
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: `plan-${sig}`, thoughtSignature: sig }, { functionCall: { id: callId, name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    stepRound = 0;
                    // Header-only continuation token: NO token in SSE body!
                    res.writeHead(200, { "content-type": "text/event-stream", "x-continuation-token": hdrTok });
                    res.write(sse(envelope(gcr(`hdr-cut-${sig}`, "MAX_TOKENS"))));
                }
            } else {
                res.writeHead(200, { "content-type": "text/event-stream" });
                res.write(sse(envelope(gcr("done", "STOP"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        // Part A: 70 distinct fingerprints after evicting tok-65-ev0 must NOT let unrelated STOP cross-talk.
        const convA = "66554433-1111-4222-8333-444455556666";
        const bodyF = () => v1Request({ convId: convA, tools: true, contents: contents("FP-F") });
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", bodyF());

        phase = "evict-same-fp";
        for (let i = 0; i < 34; i++) {
            await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", bodyF());
        }
        phase = "distinct-fps";
        for (let i = 0; i < 70; i++) {
            await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
                v1Request({ convId: convA, tools: true, contents: contents(`FP-OTHER-${i}`) }));
        }
        phase = "unrelated-stop";
        stepRound = 0;
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", bodyF());

        phase = "replay-ev0";
        const replayIdx = calls.length;
        const rReplay = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: convA, tools: true, contents: contents("FP-F"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-65-ev0" } }));
        assert.equal(rReplay.status, 200);
        assert.doesNotMatch(calls[replayIdx]!.raw, /SIG-UNRELATED/, "evicted tok-65-ev0 must NEVER cross-talk SIG-UNRELATED even after 70 distinct fingerprints");
        assert.doesNotMatch(calls[replayIdx]!.raw, /SIG-E0/, "evicted tok-65-ev0 must miss cleanly");

        // Part B: header-only continuation tokens on two same-fp tool requests isolate strictly by token.
        const convB = "77665544-1111-4222-8333-444455556666";
        const hdrBody = () => v1Request({ convId: convB, tools: true, contents: contents("HDR-SAME-FP") });
        phase = "hdr-1";
        stepRound = 0;
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", hdrBody());
        phase = "hdr-2";
        stepRound = 0;
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", hdrBody());

        phase = "hdr-replay";
        const idx1 = calls.length;
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: convB, tools: true, contents: contents("HDR-SAME-FP"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-hdr-1" } }));
        assert.match(calls[idx1]!.raw, /SIG-HDR1/, "header-only tok-hdr-1 must replay SIG-HDR1");
        assert.doesNotMatch(calls[idx1]!.raw, /SIG-HDR2/, "header-only tok-hdr-1 must NOT cross-talk SIG-HDR2");

        const idx2 = calls.length;
        await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: convB, tools: true, contents: contents("HDR-SAME-FP"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-hdr-2" } }));
        assert.match(calls[idx2]!.raw, /SIG-HDR2/, "header-only tok-hdr-2 must replay SIG-HDR2");
        assert.doesNotMatch(calls[idx2]!.raw, /SIG-HDR1/, "header-only tok-hdr-2 must NOT cross-talk SIG-HDR1");
    } finally {
        proxy?.close(); upstream.close();
    }
});

test("R6-07 (P1-4) & P2-3: native CONTEXT_SUMMARY compaction preserves token-ownership lock (no post-compact byFp cross-talk) and exact header matcher rejects metadata headers", async () => {
    // P2-3 unit checks: exact continuation-token header names only; fail closed on conflicting values.
    assert.equal(
        extractContinuationTokenFromHeaders({
            "x-continuation-token-supported": "true",
            "x-continuation-token-expiry": "decoy",
            "x-goog-continuation-token": "real-tok-1",
        }),
        "real-tok-1",
        "must ignore -supported/-expiry extension headers and pick exact x-goog-continuation-token",
    );
    assert.equal(
        extractContinuationTokenFromHeaders({
            "x-continuation-token-supported": "true",
            "x-continuation-token-expiry": "decoy",
        }),
        undefined,
        "extension headers alone must never be mistaken for a minted token",
    );
    assert.equal(
        extractContinuationTokenFromHeaders({
            "x-continuation-token": "tok-a",
            "x-goog-continuation-token": "tok-b",
        }),
        undefined,
        "conflicting exact continuation-token headers must fail closed",
    );
    assert.equal(
        extractContinuationTokenFromHeaders({
            "x-continuation-token": "tok-same",
            "x-goog-continuation-token": "tok-same",
        }),
        "tok-same",
        "identical exact headers remain accepted",
    );

    // R6-07 HTTP E2E: real token -> native <CONTEXT_SUMMARY> compaction reset -> same-fp tool STOP -> replay old token!
    const calls: Call[] = [];
    let phase: "before" | "compact" | "after" | "replay-old" = "before";
    let step = 0;
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            calls.push({ path: req.url ?? "", raw });
            if (phase === "before") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                if (step === 0) {
                    step = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "before-plan", thoughtSignature: "SIG-BEFORE-COMPACT" }, { functionCall: { id: "call_before", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    step = 0;
                    res.write(sse(envelope({ ...gcr("before-cut", "MAX_TOKENS"), continuationToken: "tok-pre-compact" })));
                }
            } else if (phase === "compact") {
                res.writeHead(200, { "content-type": "text/event-stream" });
                res.write(sse(envelope(gcr("compacted-ok", "STOP"))));
            } else if (phase === "after") {
                res.writeHead(200, {
                    "content-type": "text/event-stream",
                    "x-continuation-token-supported": "true",
                    "x-continuation-token-expiry": "decoy",
                });
                if (step === 0) {
                    step = 1;
                    res.write(sse(envelope({
                        candidates: [{
                            content: { role: "model", parts: [{ thought: true, text: "after-plan", thoughtSignature: "SIG-AFTER-COMPACT" }, { functionCall: { id: "call_after", name: "acp_status", args: {} } }] },
                            finishReason: "STOP",
                        }],
                    })));
                } else {
                    step = 0;
                    res.write(sse(envelope(gcr("after-done", "STOP"))));
                }
            } else {
                res.writeHead(200, { "content-type": "text/event-stream" });
                res.write(sse(envelope(gcr("old-tok-pipeline", "STOP"))));
            }
            res.end();
        });
    });
    upstream.listen(0, "127.0.0.1");
    let proxy: http.Server | undefined;
    try {
        await once(upstream, "listening");
        const upstreamPort = (upstream.address() as { port: number }).port;
        proxy = await startProxy(upstreamPort);
        await once(proxy, "listening");
        const proxyPort = (proxy.address() as { port: number }).port;
        const conv = "88776655-4433-4211-9988-776655443322";
        const bodyF = () => v1Request({ convId: conv, tools: true, contents: contents("Review question") });

        // 1. Pre-compact tool call mints real `tok-pre-compact` -> latches `session.metadata.v1ObservedMintedTokens = true`.
        phase = "before";
        step = 0;
        const rBefore = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", bodyF());
        assert.equal(rBefore.status, 200);
        assert.match(rBefore.text, /tok-pre-compact/);

        // Seed an old uncovered block so Antigravity native <CONTEXT_SUMMARY> triggers real `resetSessionCompression`!
        const sess = getSession(conv);
        assert.equal(sess.metadata.v1ObservedMintedTokens, true, "real minted token must latch persisted metadata flag");
        sess.state.blocks.push({
            blockId: "b1",
            tier: 1,
            summary: "pre-compact fold",
            directMessageIds: ["h_1111111111111111", "h_2222222222222222"],
            directBlockIds: [],
            effectiveMessageIds: ["h_1111111111111111", "h_2222222222222222"],
            compressedTokens: 500,
            createdAt: Date.now(),
            runId: "r1",
            active: true,
            survivedCount: 0,
            generation: "young",
        });

        // 2. Native <CONTEXT_SUMMARY> triggers `reconcileNativeCompactionBoundary` -> `resetSessionCompression`.
        phase = "compact";
        const compactBody = v1Request({
            convId: conv,
            tools: true,
            contents: [{
                role: "user",
                parts: [{
                    text: "\x3cCONTEXT_SUMMARY>\nThe following is a summary of the conversation history that has been truncated to fit within the context window:\nprior summary\n\x3c/CONTEXT_SUMMARY>",
                }],
            }],
        });
        const rCompact = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", compactBody);
        assert.equal(rCompact.status, 200);
        assert.equal(sess.state.blocks.length, 0, "native compaction must reset pre-compact blocks");
        assert.equal(sess.metadata.v1ObservedMintedTokens, true, "native compaction must NEVER clear v1ObservedMintedTokens");

        // 3. Post-compact same-fingerprint request executes tool with SIG-AFTER-COMPACT and ordinary STOP.
        phase = "after";
        step = 0;
        const rAfter = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", bodyF());
        assert.equal(rAfter.status, 200);

        // 4. Replaying pre-compact `tok-pre-compact` MUST NOT cross-talk SIG-AFTER-COMPACT!
        phase = "replay-old";
        const replayIdx = calls.length;
        const rOld = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: conv, tools: true, contents: contents("Review question"), maxOutputTokens: 8192, token: { location: "generationConfig", value: "tok-pre-compact" } }));
        assert.equal(rOld.status, 200);
        assert.doesNotMatch(calls[replayIdx]!.raw, /SIG-AFTER-COMPACT/, "R6-07: pre-compact token must NEVER cross-talk post-compact tool signature/history");
        assert.doesNotMatch(calls[replayIdx]!.raw, /SIG-BEFORE-COMPACT/, "R6-07: pre-compact token cache must stay invalidated after compaction");
    } finally {
        proxy?.close(); upstream.close();
    }
});
