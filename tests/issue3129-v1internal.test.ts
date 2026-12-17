import assert from "node:assert/strict";
import http from "node:http";
import { once } from "node:events";
import test from "node:test";

process.env.NODE_ENV = "test";
// Owner ruling 2026-12-14: with the egress plane ON (the DEFAULT since the
// 2026-12-09 ruling), anonymous requests are refused (400) instead of being
// served on the #309 prefix-affinity lane. This suite exercises the legacy
// lane, so it pins the plane OFF (the plane-ON refusal surface is pinned by
// tests/egress-identity-required.test.ts).
process.env.BILI_ROLLOUT_EGRESS_PLANE = "0";

import { createCore, defaultConfig, defaultPrompts, sanitizePackSurface } from "acp-kernel";
import { prepareGoogle } from "../src/server/prepare-google.ts";
import { googleToCore, type GoogleRequestBody } from "acp-kernel/wire";
import { getSession } from "../src/session.ts";
import { validateAntigravitySignatures } from "./wire-contract-fakes.ts";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { getUnrecognizedPathStats } from "../src/server/observability.ts";
import { extractSummaryFromSse, extractSummaryText } from "../src/preflight.ts";
import {
    extractConversationId,
    isV1BackgroundSideRequest,
    isV1ContextSummary,
    isV1InternalRequest,
    unwrapV1Internal,
    wrapV1Internal,
    unwrapV1ResponseJson,
    wrapV1ResponseJson as wrapRespJson,
    unwrapV1SseFrame,
    wrapV1SseFrame,
    v1UnwrapStream,
} from "../src/v1internal.ts";

// Antigravity (CloudCode) speaks a v1internal dialect over the Gemini wire:
// model-endpoint requests are wrapped in an outer envelope
//   { project, requestId, model, userAgent, requestType, request: {<standard GenerateContentRequest>} }
// and every response (SSE frame or JSON) is wrapped in
//   { response: <GenerateContentResponse>, traceId, metadata }.
// bili must read/write the standard fields off the INNER object and re-wrap on
// egress, key sessions by the stable "Conversation ID" UUID, and pass background
// side requests through verbatim. These tests pin all of that hermetically.

const CONV_ID = "3f9c1a6e-4b2d-4e8a-9c1f-2d5e8b7a6c4d";
const MODEL = "gemini-4-argon-high";

type Call = { path: string; raw: string };

function sse(data: unknown): string {
    return `data: ${JSON.stringify(data)}\n\n`;
}

function gcr(text: string): Record<string, unknown> {
    return {
        candidates: [{ index: 0, content: { role: "model", parts: [{ text }] }, finishReason: "STOP" }],
        usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 5, totalTokenCount: 105 },
    };
}

function envelope(resp: Record<string, unknown>): Record<string, unknown> {
    return { response: resp, traceId: "trace-xyz", metadata: {} };
}

function longContents(): { role: string; parts: { text: string }[] }[] {
    const out: { role: string; parts: { text: string }[] }[] = [];
    for (let i = 0; i < 6; i++) {
        out.push({ role: i % 2 === 0 ? "user" : "model", parts: [{ text: `Turn ${i}: ` + "marker".repeat(40) }] });
    }
    return out;
}

function systemInstruction(convId?: string): Record<string, unknown> {
    const head = "<user_information>\nCurrent Date: 2026-10-14\nOperating System: Windows 11\n";
    const tail = convId ? `\nConversation ID: ${convId}\n</user_information>` : "\n</user_information>";
    return { parts: [{ text: head + tail }] };
}

function v1Request(opts: { convId?: string; requestType?: string; model?: string; tools?: boolean }): Record<string, unknown> {
    const inner: Record<string, unknown> = {
        contents: longContents(),
        systemInstruction: systemInstruction(opts.convId),
        generationConfig: { maxOutputTokens: 4096 },
        sessionId: -3750763034362895579,
    };
    if (opts.tools) inner.tools = [];
    return {
        project: "aicode-consumers",
        requestId: `agent/${CONV_ID}`,
        model: opts.model ?? MODEL,
        userAgent: "antigravity",
        requestType: opts.requestType ?? "agent",
        request: inner,
    };
}

function makeUpstream(calls: Call[], encodeFrame: (data: unknown) => string = sse): http.Server {
    return http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const path = req.url ?? "";
            calls.push({ path, raw });
            if (path.includes(":streamGenerateContent") || path.includes(":generateContent")) {
                const { model, request } = JSON.parse(raw);
                const errors = model?.startsWith("gemini-4-") ? validateAntigravitySignatures(request) : [];
                if (errors.length) {
                    res.writeHead(400, { "content-type": "application/json" });
                    res.end(JSON.stringify({ error: { code: 400, message: errors.join(", ") } }));
                    return;
                }
                res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
                res.write(encodeFrame(envelope(gcr("hello from cloudcode"))));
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
    return startServer(proxyOptions(upstreamPort));
}

function proxyOptions(upstreamPort: number): ProxyOptions {
    return {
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
    } as unknown as ProxyOptions;
}

async function drive(proxyPort: number, upstreamPort: number, path: string, body: unknown, headers: Record<string, string> = {}): Promise<{ status: number; text: string }> {
    const resp = await fetch(`http://127.0.0.1:${proxyPort}/bili/http://127.0.0.1:${upstreamPort}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json", ...headers },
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

test("isV1InternalRequest detects the envelope and rejects standard bodies", () => {
    assert.equal(isV1InternalRequest("/v1internal:streamGenerateContent?alt=sse", v1Request({})), true);
    assert.equal(isV1InternalRequest("/v1internal:generateContent", v1Request({})), true);
    assert.equal(isV1InternalRequest("/v1internal:countTokens", { project: "p", request: {} }), true);
    // Standard Google body: top-level contents, no .request field.
    assert.equal(isV1InternalRequest("/v1internal:streamGenerateContent", { contents: longContents() }), false);
    // Non-v1internal path never counts, even with a .request field.
    assert.equal(isV1InternalRequest("/v1beta/models/x:generateContent", v1Request({})), false);
});

test("unwrapV1Internal → wrapV1Internal round-trips meta and inner", () => {
    const original = v1Request({ convId: CONV_ID, tools: true });
    const { inner, meta, model } = unwrapV1Internal(original);
    assert.equal(model, MODEL);
    assert.equal(meta.project, "aicode-consumers");
    assert.equal(meta.request, undefined, "request must be lifted out of meta");
    assert.ok(Array.isArray(inner.contents));
    assert.deepEqual(wrapV1Internal(inner, meta), original);
});

test("extractConversationId finds the UUID and returns null when absent", () => {
    assert.equal(extractConversationId(unwrapV1Internal(v1Request({ convId: CONV_ID })).inner), CONV_ID);
    assert.equal(extractConversationId(unwrapV1Internal(v1Request({ convId: undefined })).inner), null);
});

test("isV1BackgroundSideRequest classifies checkpoint vs agent turns", () => {
    const chk = unwrapV1Internal(v1Request({ requestType: "checkpoint", model: "gemini-3.5-flash-lite", tools: false }));
    assert.equal(isV1BackgroundSideRequest(chk.meta, chk.inner), true, "checkpoint sidecar bypasses");
    const micro = unwrapV1Internal(v1Request({ convId: undefined, model: "gemini-3.5-flash-lite", tools: false }));
    assert.equal(isV1BackgroundSideRequest(micro.meta, micro.inner), true, "flash-lite no-conv-id no-tools bypasses");
    const agent = unwrapV1Internal(v1Request({ convId: CONV_ID }));
    assert.equal(isV1BackgroundSideRequest(agent.meta, agent.inner), false, "agent turn with Conversation ID is not bypassed");
    const agentLite = unwrapV1Internal(v1Request({ convId: CONV_ID, model: "gemini-3.5-flash-lite", tools: true }));
    assert.equal(isV1BackgroundSideRequest(agentLite.meta, agentLite.inner), false, "flash-lite with tools + conv-id is not bypassed");
    // #8184: custom_agent (agy --agent) is the MAIN loop, not a background side request —
    // it must be managed exactly like agent. Both directions asserted (gate discipline).
    const customAgent = unwrapV1Internal(v1Request({ requestType: "custom_agent", convId: CONV_ID, tools: true }));
    assert.equal(isV1BackgroundSideRequest(customAgent.meta, customAgent.inner), false, "custom_agent turn with Conversation ID + tools is the main loop, not bypassed");
    const customAgentConvOnly = unwrapV1Internal(v1Request({ requestType: "custom_agent", convId: CONV_ID }));
    assert.equal(isV1BackgroundSideRequest(customAgentConvOnly.meta, customAgentConvOnly.inner), false, "custom_agent turn with Conversation ID is not bypassed");
    const customAgentMicro = unwrapV1Internal(v1Request({ requestType: "custom_agent", convId: undefined, model: "gemini-3.5-flash-lite", tools: false }));
    assert.equal(isV1BackgroundSideRequest(customAgentMicro.meta, customAgentMicro.inner), true, "custom_agent flash-lite micro (no conv-id, no tools) still bypasses");
});

test("response json/frame envelope helpers are idempotent and pass-through safe", () => {
    const env = JSON.stringify(envelope(gcr("x")));
    const bare = JSON.stringify(gcr("x"));
    assert.deepEqual(JSON.parse(unwrapV1ResponseJson(env)), gcr("x"), "unwrap strips one envelope");
    assert.equal(unwrapV1ResponseJson(bare), bare, "bare body passes through");
    assert.equal(unwrapV1ResponseJson("not-json"), "not-json");
    const wrappedBare = JSON.parse(wrapRespJson(bare)) as Record<string, unknown>;
    assert.deepEqual(wrappedBare.response, gcr("x"), "wrap adds one envelope around the response");
    assert.equal(typeof wrappedBare.traceId, "string", "wrap stamps a traceId slot");
    assert.deepEqual(wrappedBare.metadata, {});
    assert.equal(wrapRespJson(env), env, "already-enveloped stays put");
    assert.equal(wrapRespJson("not-json"), "not-json");
    assert.equal(wrapV1SseFrame("data: [DONE]\n\n"), "data: [DONE]\n\n", "[DONE] passthrough");
    const unwrappedFrame = unwrapV1SseFrame(wrapV1SseFrame(sse(gcr("y"))));
    const payload = unwrappedFrame.split("\n").find((l) => l.startsWith("data:"))!.slice(5).trim();
    assert.deepEqual(JSON.parse(payload), gcr("y"));
});

// #6964: a top-level `error` frame (the gRPC-gateway stream error the google
// adapter's emitError produces) must NOT be wrapped into `response` — wrapping it
// hides the error from the client (no top-level `error`, no `candidates`) and the
// whole turn dies silently as a blank message. Pin the pass-through AND that a
// genuine response is still enveloped (the fix is scoped, not blanket).
test("#6964: wrapV1ResponseJson passes a top-level error frame through, still wraps a real response", () => {
    const errFrame = JSON.stringify({ error: { code: 500, message: "upstream error 401: expired Bearer", status: "INTERNAL" } });
    assert.equal(wrapRespJson(errFrame), errFrame, "top-level error frame is NOT wrapped into response");

    // The SSE path (installV1ResponseFramer → wrapV1SseFrame) must keep the error
    // at the top level of the data payload too.
    const errSse = wrapV1SseFrame(sse({ error: { code: 500, message: "upstream error 401: expired Bearer", status: "INTERNAL" } }));
    const errPayload = errSse.split("\n").find((l) => l.startsWith("data:"))!.slice(5).trim();
    const errObj = JSON.parse(errPayload) as Record<string, unknown>;
    assert.ok("error" in errObj, "error stays at the top level of the SSE data payload");
    assert.equal(errObj.response, undefined, "the error is NOT nested inside a response envelope");

    // A genuine response (has candidates / usageMetadata, no top-level error) is
    // still enveloped — the pass-through is scoped to error-shaped frames only.
    const wrappedResp = JSON.parse(wrapRespJson(JSON.stringify(gcr("z")))) as Record<string, unknown>;
    assert.deepEqual(wrappedResp.response, gcr("z"), "a real response is still wrapped");

    // An error frame that ALSO carries response fields is ambiguous — treated as a
    // response (wrapped), matching the conservative guard.
    const hybrid = JSON.stringify({ error: { code: 500, message: "x", status: "INTERNAL" }, usageMetadata: { promptTokenCount: 1 } });
    const wrappedHybrid = JSON.parse(wrapRespJson(hybrid)) as Record<string, unknown>;
    assert.ok("response" in wrappedHybrid, "an error frame carrying response fields is enveloped (conservative)");
});

test("v1UnwrapStream unwraps an SSE stream and a JSON body", async () => {
    const enc = new TextEncoder();
    const sseBody = new ReadableStream<Uint8Array>({
        start(c) { c.enqueue(enc.encode(sse(envelope(gcr("a"))) + sse(envelope(gcr("b"))))); c.close(); },
    });
    const frames = ssePayloads(await new Response(await v1UnwrapStream(sseBody)).text());
    assert.equal(frames.length, 2);
    assert.deepEqual((frames[0] as Record<string, unknown>).candidates, gcr("a").candidates);
    assert.equal((frames[0] as Record<string, unknown>).response, undefined, "envelope stripped");

    const jsonBody = new ReadableStream<Uint8Array>({
        start(c) { c.enqueue(enc.encode(JSON.stringify(envelope({ totalTokens: 7 })))); c.close(); },
    });
    assert.deepEqual(JSON.parse(await new Response(await v1UnwrapStream(jsonBody)).text()), { totalTokens: 7 });
});

test("#3331 v1UnwrapStream: CRLF-framed SSE is unwrapped, incl. a CRLF split across chunks", async () => {
    const enc = new TextEncoder();
    // whole stream uses \r\n terminators (SSE-spec-legal); the second frame's
    // terminating CRLF is split across two chunks to exercise the hold-back.
    const f1 = `data: ${JSON.stringify(envelope(gcr("a")))}\r\n\r\n`;
    const f2 = `data: ${JSON.stringify(envelope(gcr("b")))}\r\n\r\n`;
    const sseBody = new ReadableStream<Uint8Array>({
        start(c) {
            c.enqueue(enc.encode(f1 + f2.slice(0, -1))); // ends mid-CRLF (…\r)
            c.enqueue(enc.encode(f2.slice(-1)));          // partner \n
            c.close();
        },
    });
    const frames = ssePayloads(await new Response(await v1UnwrapStream(sseBody)).text());
    assert.equal(frames.length, 2, "both CRLF frames unwrapped");
    assert.deepEqual((frames[0] as Record<string, unknown>).candidates, gcr("a").candidates);
    assert.deepEqual((frames[1] as Record<string, unknown>).candidates, gcr("b").candidates);
    assert.equal((frames[0] as Record<string, unknown>).response, undefined, "envelope stripped");
});

test("#3129 A: an enveloped Antigravity turn round-trips the envelope end-to-end", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: CONV_ID, tools: true }));
        assert.equal(status, 200, `Antigravity turn must succeed, got HTTP ${status}: ${text.slice(0, 300)}`);

        const seen = JSON.parse(calls[0].raw) as Record<string, unknown>;
        assert.equal(seen.project, "aicode-consumers", "egress re-wrap restores the outer envelope");
        assert.equal(seen.model, MODEL);
        const inner = seen.request as Record<string, unknown>;
        assert.ok(Array.isArray(inner.contents) && inner.contents.length > 0, "request.contents carried inside the envelope");
        assert.ok(Array.isArray(inner.tools) && (inner.tools as unknown[]).length >= 1, "main turn enters the pipeline (compress tool injected)");

        const frames = ssePayloads(text);
        assert.ok(frames.length >= 1, `expected at least one SSE frame, got: ${text.slice(0, 300)}`);
        for (const f of frames) {
            const fr = f as Record<string, unknown>;
            assert.ok(fr.response !== undefined, "client frame re-wrapped in {response}");
            assert.ok(((fr.response as Record<string, unknown>).candidates as Array<Record<string, unknown>> | undefined)?.[0]?.content);
        }
        assert.match(text, /hello from cloudcode/);
    } finally {
        proxy.close(); upstream.close();
    }
});

test("#8184: a custom_agent main turn (agy --agent) is managed, not passed through verbatim", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ requestType: "custom_agent", convId: CONV_ID, tools: true }));
        assert.equal(status, 200, `custom_agent main turn must succeed, got HTTP ${status}: ${text.slice(0, 300)}`);

        const seen = JSON.parse(calls[0].raw) as Record<string, unknown>;
        assert.equal(seen.requestType, "custom_agent", "egress re-wrap preserves the custom_agent requestType");
        assert.equal(seen.project, "aicode-consumers", "egress re-wrap restores the outer envelope");
        const inner = seen.request as Record<string, unknown>;
        assert.ok(Array.isArray(inner.contents) && inner.contents.length > 0, "request.contents carried inside the envelope");
        assert.ok(Array.isArray(inner.tools) && (inner.tools as unknown[]).length >= 1, "custom_agent main turn enters the pipeline (compress tool injected), not verbatim passthrough");

        const frames = ssePayloads(text);
        assert.ok(frames.length >= 1, `expected at least one SSE frame, got: ${text.slice(0, 300)}`);
        for (const f of frames) {
            const fr = f as Record<string, unknown>;
            assert.ok(fr.response !== undefined, "client frame re-wrapped in {response}");
        }
        assert.match(text, /hello from cloudcode/);
    } finally {
        proxy.close(); upstream.close();
    }
});

const summary = "\x3cCONTEXT_SUMMARY>\nThe following is a summary of the conversation history that has been truncated to fit within the context window:\n\nThis summary was generated at 12:00.\nEarlier work.\n\x3c/CONTEXT_SUMMARY>";

test("Antigravity compact framing excludes ordinary prompts and standard Google endpoints", () => {
    const path = "/v1internal:generateContent";
    const first = { role: "user", text: summary };
    assert.ok(isV1ContextSummary(path, { ...first, text: summary.replaceAll("\n", "\r\n") }));
    assert.equal(isV1ContextSummary("/v1beta/models/m:generateContent", first), false);
    assert.equal(isV1ContextSummary(path, { ...first, role: "assistant" }), false);
    assert.equal(isV1ContextSummary(path, { ...first, text: "Quote: " + summary }), false);
    assert.equal(isV1ContextSummary(path, { ...first, text: summary.slice(0, -1) }), false);
    assert.equal(isV1ContextSummary(path, { ...first, text: "\x3cCONTEXT_SUMMARY>example\x3c/CONTEXT_SUMMARY>" }), false);
});

const compactCases = {
    landing: "preserves the signed parallel batch after the two-message landing",
    replay: "preserves the signed parallel batch on an eight-message replay",
    plugin: "does not rebase a plugin session despite majority coverage loss",
    title: "does not rebase a title request despite majority coverage loss",
};
for (const [scenario, description] of Object.entries(compactCases)) {
    test("Antigravity compact " + description, async (t) => {
        const calls: Call[] = [];
        const upstream = makeUpstream(calls);
        upstream.listen(0, "127.0.0.1");
        await once(upstream, "listening");
        t.after(() => { upstream.close(); });
        const upstreamPort = (upstream.address() as { port: number }).port;
        const proxy = await startProxy(upstreamPort);
        await once(proxy, "listening");
        t.after(() => { proxy.close(); });
        const proxyPort = (proxy.address() as { port: number }).port;
        const convId = crypto.randomUUID();
        const body = v1Request({ convId, tools: true });
        const inner = body.request as GoogleRequestBody;
        const parts = ["update_focus", "read_file", "run_command"].map((name, i) => ({
            functionCall: { name, args: { index: i } }, ...(i === 0 ? { thoughtSignature: "c2ln" } : {}),
        }));
        const results = parts.map(({ functionCall }) => ({ functionResponse: { name: functionCall.name, response: { ok: true } } }));
        inner.contents = [
            { role: "user", parts: [{ text: summary }] },
            { role: "user", parts: [{ text: "\x3cUSER_REQUEST>\nContinue\n\x3c/USER_REQUEST>" }] },
            { role: "model", parts },
            { role: "user", parts: results },
        ];
        const { msgs } = googleToCore(inner);
        assert.equal(msgs.length, 8);
        const session = getSession(convId);
        // A repeated call and result have the same content-derived ids as
        // an old folded pair. All other covered history was compacted away.
        const ids = [msgs[2].id, msgs[5].id, ...Array.from({ length: 20 }, (_, i) => "old-" + i)];
        const stale = {
            blockId: "b1", runId: "r1", tier: 1, summary: "stale summary",
            directMessageIds: ids, effectiveMessageIds: ids, directBlockIds: [],
            compressedTokens: 500, createdAt: Date.now(), survivedCount: 0, generation: "young", active: true,
        } satisfies (typeof session.state.blocks)[number];
        session.state.blocks.push(stale);
        const send = () => drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", body);
        if (scenario === "plugin" || scenario === "title") {
            // Same two-message landing as the positive control. Change only
            // the plugin headers or the output budget that marks a title.
            inner.contents.splice(2);
            if (scenario === "plugin") {
                const response = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", body,
                    { "x-bili-plugin": "omp", "x-bili-plugin-conversation": convId });
                assert.equal(response.status, 200, response.text.slice(0, 300));
                assert.equal(session.metadata.pluginAgent, "omp");
            } else {
                // HTTP side requests bypass the main session. Exercise the
                // title guard in prepareGoogle itself against the seeded fold.
                inner.generationConfig = { maxOutputTokens: 200 };
                const req = { url: "/v1internal:streamGenerateContent?alt=sse", headers: {} } as http.IncomingMessage;
                const opts = proxyOptions(upstreamPort);
                await prepareGoogle(inner, opts, createCore(), opts.kernelConfig, defaultPrompts, {}, () => {},
                    session, false, 10_000, MODEL, true, false, opts.upstream, req);
            }
            assert.equal(session.stats.requests, 1, "the seeded session reached prepareGoogle");
            assert.equal(session.metadata.nativeCompactionAt, undefined);
            assert.ok(session.state.blocks.some(b => b.blockId === "b1"));
            return;
        }
        if (scenario === "landing") {
            const tail = inner.contents.splice(2);
            assert.equal((await send()).status, 200);
            assert.equal(session.state.blocks.length, 0, "rebase before any repeated calls arrive");
            inner.contents.push(...tail);
        }
        const response = await send();
        assert.equal(response.status, 200, response.text.slice(0, 300));
        const forwarded: GoogleRequestBody = JSON.parse(calls.at(-1)!.raw).request;
        assert.deepEqual(forwarded.contents.flatMap(c => c.parts).filter(p => p.functionCall), parts);
        assert.deepEqual(forwarded.contents.flatMap(c => c.parts).filter(p => p.functionResponse), results);
        assert.equal(session.state.blocks.length, 0);

        // The summary remains at the front for the rest of the conversation.
        // A new fold whose coverage is still present must survive that resend.
        const fresh = [msgs[1].id];
        session.state.blocks.push({ ...stale, blockId: "b2", summary: "new fold", directMessageIds: fresh, effectiveMessageIds: fresh });
        assert.equal((await send()).status, 200);
        assert.ok(session.state.blocks.some(b => b.blockId === "b2" && b.active));

        // P1-6: a new fold covering post-remint `_1` ids under the SAME
        // <CONTEXT_SUMMARY> generation must NOT trigger a spurious compact reset
        // even if v1CompactedSummaryFp is absent (e.g. cold reload).
        delete session.metadata.v1CompactedSummaryFp;
        const remintedId = `${msgs[1].id}_1`;
        session.state.blocks = [
            { ...stale, blockId: "b1", active: false },
            { ...stale, blockId: "b3", summary: "reminted fold", directMessageIds: [remintedId], effectiveMessageIds: [remintedId], active: true },
        ];
        session.state.remintBindings = { [msgs[1].id]: remintedId };
        assert.equal((await send()).status, 200);
        assert.ok(
            session.state.blocks.some(b => b.blockId === "b3" && b.active),
            "post-remint active block must survive same-generation <CONTEXT_SUMMARY> resend (P1-6)",
        );
    });
}

test("#3129 B: a CLI-style request with no Conversation ID still resolves identity", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ convId: undefined }));
        assert.equal(status, 200, `no-conv-id turn must resolve via content affinity, got HTTP ${status}: ${text.slice(0, 300)}`);
        assert.match(text, /hello from cloudcode/);
    } finally {
        proxy.close(); upstream.close();
    }
});

test("multiline CloudCode SSE preserves the model reply through the real proxy", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls, data =>
        JSON.stringify(data, null, 2).split("\n").map(line => `data: ${line}`).join("\n") + "\n\n");
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse",
            v1Request({ convId: "b29caf80-933b-40c7-8e15-089ab49d2774", tools: true }));
        assert.equal(status, 200);
        const frames = ssePayloads(text) as Array<{ response?: { candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }> } }>;
        const texts = frames.flatMap(frame => frame.response?.candidates ?? [])
            .flatMap(candidate => candidate.content?.parts ?? []).map(part => part.text ?? "").join("");
        assert.equal(texts, "hello from cloudcode", "the inner model text must reach the client exactly once");
        assert.equal(calls.length, 1, "a complete reply must not trigger a continuation request");
        assert.doesNotMatch(text, /upstream_stream_truncated/);
    } finally {
        proxy.close();
        upstream.close();
    }
});

test("#3129 C: background side requests bypass the pipeline and pass through verbatim", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", v1Request({ requestType: "checkpoint", model: "gemini-3.5-flash-lite", tools: false }));
        assert.equal(status, 200, `checkpoint side request must pass through, got HTTP ${status}: ${text.slice(0, 300)}`);

        const seen = JSON.parse(calls[0].raw) as Record<string, unknown>;
        assert.equal(seen.requestType, "checkpoint");
        const inner = seen.request as Record<string, unknown>;
        assert.ok(!Array.isArray(inner.tools) || (inner.tools as unknown[]).length === 0, "bypass must NOT inject the compress tool");
        const frames = ssePayloads(text);
        assert.ok(frames.length >= 1 && (frames[0] as Record<string, unknown>).response !== undefined, "already-enveloped response streams back verbatim");
    } finally {
        proxy.close(); upstream.close();
    }
});

test("#3129 E: a non-streaming countTokens response is re-wrapped into the envelope", async () => {
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:countTokens", v1Request({ convId: CONV_ID, tools: true }));
        assert.equal(status, 200, `countTokens must succeed, got HTTP ${status}: ${text.slice(0, 300)}`);
        // Egress re-wrap on the request.
        const seen = JSON.parse(calls[0].raw) as Record<string, unknown>;
        assert.equal(seen.project, "aicode-consumers");
        assert.ok((seen.request as Record<string, unknown>).contents);
        // Non-streaming JSON response must come back enveloped in {"response":...}.
        const parsed = JSON.parse(text) as Record<string, unknown>;
        assert.ok(parsed.response !== undefined, `client JSON must be enveloped, got: ${text.slice(0, 200)}`);
        assert.deepEqual((parsed.response as Record<string, unknown>).totalTokens, 42);
    } finally {
        proxy.close(); upstream.close();
    }
});

test("#3129 D: v1internal control-plane paths are exempt from unrecognized-path stats", async () => {
    const countOf = (ep: string): number => {
        for (const [k, n] of Object.entries(getUnrecognizedPathStats().paths)) if (k.includes(ep)) return n;
        return 0;
    };
    const beforeFetch = countOf("fetchUserInfo");
    const calls: Call[] = [];
    const upstream = makeUpstream(calls);
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const { status, text } = await drive(proxyPort, upstreamPort, "/v1internal:fetchUserInfo", {});
        assert.equal(status, 200, `control-plane passthrough must succeed, got HTTP ${status}: ${text.slice(0, 200)}`);
        assert.match(text, /userInfo/);
        // The control-plane endpoint must never be recorded as an unrecognized path.
        assert.equal(countOf("fetchUserInfo"), beforeFetch, "fetchUserInfo leaked into unrecognized-path stats");
    } finally {
        proxy.close(); upstream.close();
    }
});

test("extractSummaryText and extractSummaryFromSse unwrap v1internal response envelopes while preserving standard Google responses", () => {
    const summaryText = "TASK AS OF THIS BLOCK: summarized v1internal range with full fidelity and context.";
    // Enveloped v1internal SSE and JSON responses
    assert.equal(extractSummaryFromSse("google", sse(envelope(gcr(summaryText)))), summaryText);
    assert.equal(extractSummaryText("google", envelope(gcr(summaryText))), summaryText);
    // Negative control: standard unwrapped Google SSE and JSON responses remain intact
    assert.equal(extractSummaryFromSse("google", sse(gcr(summaryText))), summaryText);
    assert.equal(extractSummaryText("google", gcr(summaryText)), summaryText);
});

test("v1internal preflight summarization wraps the summary request in the v1internal envelope and unwraps the enveloped summary response", async () => {
    const calls: Call[] = [];
    const summaryReply = "TASK AS OF THIS BLOCK: compressed earlier v1internal turns preserving all technical artifacts, file paths, and decisions.";
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            const raw = Buffer.concat(chunks).toString("utf8");
            const path = req.url ?? "";
            calls.push({ path, raw });
            const parsed = JSON.parse(raw) as Record<string, unknown>;
            if (path.startsWith("/v1internal:")) {
                // Real CloudCode rejects top-level contents / systemInstruction on /v1internal:* with HTTP 400
                if ("contents" in parsed || "systemInstruction" in parsed || !parsed.request || typeof parsed.request !== "object") {
                    res.writeHead(400, { "content-type": "application/json" });
                    res.end(JSON.stringify({
                        error: {
                            code: 400,
                            message: "Invalid JSON payload received. Unknown name \"contents\": Cannot find field.\nInvalid JSON payload received. Unknown name \"systemInstruction\": Cannot find field.",
                            status: "INVALID_ARGUMENT",
                        },
                    }));
                    return;
                }
                const inner = parsed.request as Record<string, unknown>;
                const sysText = JSON.stringify(inner.systemInstruction ?? "");
                res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
                if (sysText.includes("Write a tier-1 compression summary")) {
                    res.end(sse(envelope(gcr(summaryReply))));
                    return;
                }
                // Main turn: report usage above the 10_000 window so the next turn triggers preflight compression
                res.end(sse(envelope({
                    candidates: [{ index: 0, content: { role: "model", parts: [{ text: "hello from cloudcode" }] }, finishReason: "STOP" }],
                    usageMetadata: { promptTokenCount: 12_000, candidatesTokenCount: 30, totalTokenCount: 12_030 },
                })));
                return;
            }
            // Standard Google wire negative control (/v1beta/models/...)
            if ("request" in parsed) {
                res.writeHead(400, { "content-type": "application/json" });
                res.end(JSON.stringify({ error: { code: 400, message: "Unexpected v1internal envelope on standard Google endpoint" } }));
                return;
            }
            const sysText = JSON.stringify(parsed.systemInstruction ?? "");
            res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache" });
            if (sysText.includes("Write a tier-1 compression summary")) {
                res.end(sse(gcr(summaryReply)));
                return;
            }
            res.end(sse({
                candidates: [{ index: 0, content: { role: "model", parts: [{ text: "hello from standard google" }] }, finishReason: "STOP" }],
                usageMetadata: { promptTokenCount: 12_000, candidatesTokenCount: 30, totalTokenCount: 12_030 },
            }));
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const preflightConvId = "e4cd2260-fc13-4253-8e5f-894aa8f01449";
        const bigContents = () => {
            const out: { role: string; parts: { text: string }[] }[] = [];
            for (let i = 0; i < 12; i++) {
                out.push({
                    role: i % 2 === 0 ? "user" : "model",
                    parts: [{ text: `Turn ${i}: ` + `detailed payload segment ${i} `.repeat(120) }],
                });
            }
            return out;
        };
        const reqBody = {
            ...v1Request({ convId: preflightConvId, tools: true }),
            continuationToken: "stale-token-should-not-leak-to-summary",
            request: {
                contents: bigContents(),
                systemInstruction: systemInstruction(preflightConvId),
                generationConfig: { maxOutputTokens: 1024 },
                sessionId: -3750763034362895579,
                tools: [],
            },
        };
        // Turn 1 settles the 12_000-token usage baseline (> 10_000 window).
        const turn1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", reqBody);
        assert.equal(turn1.status, 200, `turn 1 must succeed, got HTTP ${turn1.status}: ${turn1.text.slice(0, 300)}`);

        // Turn 2 triggers preflight compression on the v1internal lane.
        const turn2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", reqBody);
        assert.equal(turn2.status, 200, `turn 2 preflight on v1internal must succeed without 400/502, got HTTP ${turn2.status}: ${turn2.text.slice(0, 400)}`);
        assert.match(turn2.text, /hello from cloudcode/);

        // Verify the summarization call itself was wrapped in the v1internal envelope and stripped continuationToken.
        const summaryCalls = calls.filter((c) => c.path.startsWith("/v1internal:") && c.raw.includes("Write a tier-1 compression summary"));
        assert.ok(summaryCalls.length >= 1, `expected at least 1 v1internal preflight summary call, saw ${summaryCalls.length}`);
        const sumParsed = JSON.parse(summaryCalls[0].raw) as Record<string, unknown>;
        assert.equal(sumParsed.project, "aicode-consumers");
        assert.equal(sumParsed.model, MODEL);
        assert.equal(sumParsed.userAgent, "antigravity");
        assert.equal(sumParsed.continuationToken, undefined, "summary call must not inherit continuationToken from v1Meta");
        assert.equal(sumParsed.contents, undefined, "top-level contents must not appear on v1internal summary call");
        assert.ok(sumParsed.request && typeof sumParsed.request === "object", "summary payload must live under .request");

        // Negative control: standard Google endpoint (/v1beta/models/...) must NOT wrap preflight summary calls in v1internal envelope.
        const stdBody = {
            contents: bigContents(),
            systemInstruction: systemInstruction("a1b2c3d4-e5f6-4a7b-8c9d-0e1f2a3b4c5d"),
            generationConfig: { maxOutputTokens: 1024 },
        };
        const stdPath = `/v1beta/models/${MODEL}:streamGenerateContent?alt=sse`;
        const stdTurn1 = await drive(proxyPort, upstreamPort, stdPath, stdBody);
        assert.equal(stdTurn1.status, 200);
        const stdTurn2 = await drive(proxyPort, upstreamPort, stdPath, stdBody);
        assert.equal(stdTurn2.status, 200, `standard Google preflight must remain unwrapped, got HTTP ${stdTurn2.status}: ${stdTurn2.text.slice(0, 300)}`);
        const stdSummaryCalls = calls.filter((c) => c.path.startsWith("/v1beta/") && c.raw.includes("Write a tier-1 compression summary"));
        assert.ok(stdSummaryCalls.length >= 1, "expected standard Google preflight summary call");
        const stdSumParsed = JSON.parse(stdSummaryCalls[0].raw) as Record<string, unknown>;
        assert.equal(stdSumParsed.request, undefined, "standard Google summary call must not carry v1internal .request wrapper");
        assert.ok(Array.isArray(stdSumParsed.contents), "standard Google summary call must keep top-level contents");
    } finally {
        proxy.close();
        upstream.close();
    }
});

test("P1-F: first-sight <CONTEXT_SUMMARY> with 0 prior blocks records v1CompactedSummaryFp so later folds in same generation never reset", async () => {
    const upstream = http.createServer((_req, res) => {
        res.writeHead(200, { "content-type": "text/event-stream" });
        res.end(`data: ${JSON.stringify({ response: { candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }], usageMetadata: { promptTokenCount: 200, candidatesTokenCount: 10 } } })}\n\n`);
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const convId = "c0d1f1ed-1111-4222-8333-444455556666";
        const summaryTurn = {
            role: "user",
            parts: [{ text: "\x3cCONTEXT_SUMMARY\x3e\nThe following is a summary of the conversation history that has been truncated to fit within the context window:\n\nThis summary was generated at 12:00.\nPrior summary generation 1.\n\x3c/CONTEXT_SUMMARY\x3e" }],
        };
        const base = v1Request({ convId, tools: true });
        const baseReq = base.request as Record<string, unknown>;
        const req1 = {
            ...base,
            request: {
                ...baseReq,
                contents: [summaryTurn, { role: "user", parts: [{ text: "Continue work." }] }],
            },
        };
        const r1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", req1);
        assert.equal(r1.status, 200);
        const session = getSession(convId);
        assert.ok(
            typeof session.metadata.v1CompactedSummaryFp === "string" && session.metadata.v1CompactedSummaryFp.length === 16,
            "first sight of <CONTEXT_SUMMARY> must stamp v1CompactedSummaryFp even with 0 prior blocks",
        );
        const fpAfterFirst = session.metadata.v1CompactedSummaryFp;
        // Now simulate a new block created later in the same compacted generation
        // whose covered ids happen to be absent on a subsequent resend of the
        // SAME summary generation — must NOT misclassify as a new compaction!
        session.state.blocks.push({
            blockId: "b1",
            runId: "r1",
            tier: 1,
            summary: "new fold in same generation",
            directMessageIds: ["h_deadbeef00000001", "h_deadbeef00000002"],
            directBlockIds: [],
            effectiveMessageIds: ["h_deadbeef00000001", "h_deadbeef00000002"],
            compressedTokens: 400,
            createdAt: Date.now(),
            survivedCount: 0,
            generation: "young",
            active: true,
        });
        const req2 = {
            ...base,
            request: {
                ...baseReq,
                contents: [
                    summaryTurn,
                    { role: "model", parts: [{ text: "ack" }] },
                    { role: "user", parts: [{ text: "next step" }] },
                ],
            },
        };
        const r2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", req2);
        assert.equal(r2.status, 200);
        assert.equal(session.metadata.v1CompactedSummaryFp, fpAfterFirst);
        assert.equal(session.state.blocks.length, 1, "same <CONTEXT_SUMMARY> generation must NOT trigger a second compaction reset");
    } finally {
        proxy.close();
        upstream.close();
    }
});

test("R4 P0-1 HTTP E2E: short 2-message agent / custom_agent / checkpoint requests interleaved between full replays preserve established remintBindings", async () => {
    const seenBodies: Array<Record<string, unknown>> = [];
    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
            try {
                seenBodies.push(JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>);
            } catch { /* ignore */ }
            res.writeHead(200, { "content-type": "text/event-stream" });
            res.end(`data: ${JSON.stringify({ response: { candidates: [{ content: { role: "model", parts: [{ text: "ok" }] }, finishReason: "STOP" }], usageMetadata: { promptTokenCount: 200, candidatesTokenCount: 10 } } })}\n\n`);
        });
    });
    upstream.listen(0, "127.0.0.1");
    await once(upstream, "listening");
    const upstreamPort = (upstream.address() as { port: number }).port;
    const proxy = await startProxy(upstreamPort);
    await once(proxy, "listening");
    const proxyPort = (proxy.address() as { port: number }).port;
    try {
        const convId = "f4001000-1111-4222-8333-444455556666";
        const base = v1Request({ convId, tools: true });
        const baseReq = base.request as Record<string, unknown>;
        const opening = { role: "user", parts: [{ text: "opening task prompt alpha" }] };
        const firstAns = { role: "model", parts: [{ text: "first folded assistant response" }] };
        const dupTurns = [
            { role: "user", parts: [{ text: "repeated user turn one" }] },
            { role: "model", parts: [{ text: "repeated model reply two" }] },
            { role: "user", parts: [{ text: "repeated user turn three" }] },
        ];
        const freshAnchor = [
            { role: "user", parts: [{ text: "fresh intermediate question" }] },
            { role: "model", parts: [{ text: "fresh intermediate answer" }] },
        ];
        const fullContents = [
            opening,
            firstAns,
            ...freshAnchor,
            ...dupTurns,
            { role: "user", parts: [{ text: "latest follow-up question" }] },
        ];

        // Seed session via initial full request so session exists with real derived ids.
        const rSeed = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", {
            ...base,
            requestType: "agent",
            request: { ...baseReq, contents: [opening, firstAns, ...dupTurns] },
        });
        assert.equal(rSeed.status, 200);
        const session = getSession(convId);
        const coveredIds = Object.keys(session.state.messageRefs.byRaw).filter((id) => session.state.messageRefs.byRaw[id] !== "m00001");
        assert.equal(coveredIds.length, 4);
        const dupCovered = coveredIds.slice(1);
        session.state.blocks.push({
            blockId: "b1",
            runId: "r1",
            tier: 1,
            directMessageIds: coveredIds,
            directBlockIds: [],
            effectiveMessageIds: coveredIds,
            summary: "folded history b1",
            compressedTokens: 40,
            createdAt: Date.now() - 10_000,
            survivedCount: 0,
            generation: "young",
            active: true,
        });
        session.state.remintBindings = Object.fromEntries(dupCovered.map((id) => [id, `${id}_1`]));
        let nextSeq = 10;
        for (const id of dupCovered) {
            const ref = `m${String(nextSeq++).padStart(5, "0")}`;
            session.state.messageRefs.byRaw[`${id}_1`] = ref;
            session.state.messageRefs.byRef[ref] = `${id}_1`;
        }
        session.state.lastPassIds = undefined; // simulate cold load

        // 1. Full replay after cold load.
        const rFull1 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", {
            ...base,
            requestType: "agent",
            request: { ...baseReq, contents: fullContents },
        });
        assert.equal(rFull1.status, 200);
        assert.equal(Object.keys(session.state.remintBindings ?? {}).length, 3);

        // 2. Interleave short 2-message requests across agent, custom_agent, and checkpoint.
        for (const reqType of ["agent", "custom_agent", "checkpoint"] as const) {
            const rShort = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", {
                ...base,
                requestType: reqType,
                request: { ...baseReq, contents: freshAnchor },
            });
            assert.equal(rShort.status, 200);
            assert.equal(
                Object.keys(session.state.remintBindings ?? {}).length,
                3,
                `short 2-msg ${reqType} request must NOT wipe established remintBindings`,
            );
        }

        // 3. Subsequent full replay must still send all 3 legitimate duplicate turns upstream!
        const beforeIdx = seenBodies.length;
        const rFull2 = await drive(proxyPort, upstreamPort, "/v1internal:streamGenerateContent?alt=sse", {
            ...base,
            requestType: "agent",
            request: { ...baseReq, contents: fullContents },
        });
        assert.equal(rFull2.status, 200);
        const forwardedText = JSON.stringify(seenBodies[beforeIdx]);
        assert.match(forwardedText, /repeated user turn one/);
        assert.match(forwardedText, /repeated model reply two/);
        assert.match(forwardedText, /repeated user turn three/);
        assert.equal(Object.keys(session.state.remintBindings ?? {}).length, 3);
    } finally {
        proxy.close();
        upstream.close();
    }
});

test("R5 P0-B: prepareGoogle preserves verified remintBindings when old 'done'/'before' recur across off/warn/repair modes", async () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const savedMode = process.env.BILI_FOLD_RECONCILE;
    try {
        for (const mode of ["off", "warn", "repair"] as const) {
            process.env.BILI_FOLD_RECONCILE = mode;
            const session = getSession(`r5-p0b-prepare-${mode}-${Date.now()}`);
            const rawHistory: GoogleRequestBody = {
                contents: [
                    { role: "user", parts: [{ text: "original" }] },
                    { role: "model", parts: [{ text: "ack" }] },
                    { role: "user", parts: [{ text: "repeat" }] },
                    { role: "model", parts: [{ text: "ok" }] },
                    { role: "user", parts: [{ text: "go" }] },
                    { role: "model", parts: [{ text: "done" }] },
                    { role: "user", parts: [{ text: "before" }] },
                ],
            };
            const converted = googleToCore(rawHistory).msgs;
            session.state.blocks.push({
                blockId: "b1",
                tier: 1,
                summary: "folded b1",
                directMessageIds: converted.slice(1, 5).map((m) => m.id),
                directBlockIds: [],
                effectiveMessageIds: converted.slice(1, 5).map((m) => m.id),
                compressedTokens: 200,
                createdAt: Date.now(),
                runId: "r1",
                active: true,
                survivedCount: 0,
                generation: "young",
            });
            converted.forEach((m, i) => {
                const ref = `m${String(i + 1).padStart(5, "0")}`;
                session.state.messageRefs.byRaw[m.id] = ref;
                session.state.messageRefs.byRef[ref] = m.id;
            });
            session.state.lastPassIds = [converted[0]!.id, converted[5]!.id, converted[6]!.id];

            const fakeOpts = {
                port: 0,
                host: "127.0.0.1",
                upstream: "http://127.0.0.1",
                routes: {},
                modelContextLimit: 100_000,
                kernelConfig: cfg,
                compress: { injectTool: true, injectNudge: false },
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
            } as unknown as ProxyOptions;
            const fakeReq = { headers: {}, url: "/v1internal:streamGenerateContent?alt=sse" } as unknown as http.IncomingMessage;
            const runPrepare = (body: GoogleRequestBody) =>
                prepareGoogle(
                    body,
                    fakeOpts,
                    core,
                    cfg,
                    defaultPrompts,
                    sanitizePackSurface({}),
                    () => {},
                    session,
                    false,
                    100_000,
                    "gemini-4-neon-xhigh",
                    true,
                    true,
                    "http://127.0.0.1",
                    fakeReq,
                );

            // Turn 1: re-execute original -> ack -> repeat -> ok -> go
            const turn1Body: GoogleRequestBody = { contents: rawHistory.contents.slice(0, 5) };
            await runPrepare(turn1Body);
            assert.equal(Object.keys(session.state.remintBindings ?? {}).length, 4, `${mode} Turn 1 must mint 4 bindings`);

            // Turn 2: model repeats old 'done' + new question
            const turn2Body: GoogleRequestBody = {
                contents: [
                    ...rawHistory.contents.slice(0, 5),
                    { role: "model", parts: [{ text: "done" }] },
                    { role: "user", parts: [{ text: "new question" }] },
                ],
            };
            const p2 = await runPrepare(turn2Body);
            assert.equal(Object.keys(session.state.remintBindings ?? {}).length, 4, `${mode} Turn 2 repeated 'done' must keep 4 bindings`);
            for (const label of ["ack", "repeat", "ok", "go"]) {
                assert.ok(p2.body.includes(label), `${mode} Turn 2 outbound must retain '${label}'`);
            }

            // Turn 3: old 'before' repeats too
            const turn3Body: GoogleRequestBody = {
                contents: [
                    ...turn2Body.contents,
                    { role: "user", parts: [{ text: "before" }] },
                    { role: "model", parts: [{ text: "continue" }] },
                ],
            };
            const p3 = await runPrepare(turn3Body);
            assert.equal(Object.keys(session.state.remintBindings ?? {}).length, 4, `${mode} Turn 3 must still keep 4 bindings`);
            for (const label of ["ack", "repeat", "ok", "go"]) {
                assert.ok(p3.body.includes(label), `${mode} Turn 3 outbound must retain '${label}'`);
            }
        }
    } finally {
        if (savedMode === undefined) delete process.env.BILI_FOLD_RECONCILE;
        else process.env.BILI_FOLD_RECONCILE = savedMode;
    }
});

test("R6-03 (P1-1B): restoring full original history alongside verified duplicate tail reactivates old block without doubling to _2", async () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const session = getSession(`r6-03-coexist-${Date.now()}`);
    const N = 24;
    const origParts = Array.from({ length: N }, (_, i) => ({
        role: i % 2 === 0 ? ("model" as const) : ("user" as const),
        parts: [{ text: `step-payload-${i}` }],
    }));
    const baseHistory: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "original-opening" }] },
            ...origParts,
            { role: "model", parts: [{ text: "done-anchor" }] },
            { role: "user", parts: [{ text: "before-anchor" }] },
        ],
    };
    const converted = googleToCore(baseHistory).msgs;
    session.state.blocks.push({
        blockId: "b1",
        tier: 1,
        summary: "folded-step-summary",
        directMessageIds: converted.slice(1, 1 + N).map((m) => m.id),
        directBlockIds: [],
        effectiveMessageIds: converted.slice(1, 1 + N).map((m) => m.id),
        compressedTokens: 1_200,
        createdAt: Date.now(),
        runId: "r1",
        active: true,
        survivedCount: 0,
        generation: "young",
    });
    converted.forEach((m, i) => {
        const ref = `m${String(i + 1).padStart(5, "0")}`;
        session.state.messageRefs.byRaw[m.id] = ref;
        session.state.messageRefs.byRef[ref] = m.id;
    });
    session.state.lastPassIds = [converted[0]!.id, converted[1 + N]!.id, converted[2 + N]!.id];

    const fakeOpts = {
        port: 0,
        host: "127.0.0.1",
        upstream: "http://127.0.0.1",
        routes: {},
        modelContextLimit: 200_000,
        kernelConfig: cfg,
        compress: { injectTool: true, injectNudge: false },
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
    } as unknown as ProxyOptions;
    const fakeReq = { headers: {}, url: "/v1internal:streamGenerateContent?alt=sse" } as unknown as http.IncomingMessage;
    const runPrepare = (body: GoogleRequestBody) =>
        prepareGoogle(
            body,
            fakeOpts,
            core,
            cfg,
            defaultPrompts,
            sanitizePackSurface({}),
            () => {},
            session,
            false,
            200_000,
            "gemini-4-neon-xhigh",
            true,
            true,
            "http://127.0.0.1",
            fakeReq,
        );

    // Step 1: legitimate duplicate without original prefix -> mints N verified `_1` bindings.
    const dupOnlyBody: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "original-opening" }] },
            { role: "model", parts: [{ text: "done-anchor" }] },
            { role: "user", parts: [{ text: "before-anchor" }] },
            ...origParts,
        ],
    };
    const p1 = await runPrepare(dupOnlyBody);
    assert.equal(Object.keys(session.state.remintBindings ?? {}).length, N);
    assert.equal((String(p1.body).match(/step-payload-/g) ?? []).length, N);

    // Step 2 & 3: client restores BOTH the full original prefix AND the legitimate
    // duplicate tail -> old block b1 MUST reactivate and wire MUST contain ONLY
    // ONE copy (N messages, NOT 2*N) across repeated replays!
    const bothBody: GoogleRequestBody = {
        contents: [
            { role: "user", parts: [{ text: "original-opening" }] },
            ...origParts,
            { role: "model", parts: [{ text: "done-anchor" }] },
            { role: "user", parts: [{ text: "before-anchor" }] },
            ...origParts,
        ],
    };
    for (const replay of [1, 2]) {
        const p = await runPrepare(bothBody);
        const bodyStr = String(p.body);
        assert.equal(session.state.blocks.find((b) => b.blockId === "b1")?.active, true, `replay ${replay}: b1 must be active`);
        assert.ok(bodyStr.includes("folded-step-summary"), `replay ${replay}: b1 summary must appear on wire`);
        assert.equal(
            (bodyStr.match(/step-payload-/g) ?? []).length,
            N,
            `replay ${replay}: wire must carry exactly ${N} duplicate payloads (no doubling to ${N * 2})`,
        );
    }
});
