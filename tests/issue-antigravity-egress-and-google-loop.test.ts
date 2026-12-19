import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { once } from "node:events";
import test from "node:test";

process.env.NODE_ENV = "test";
// Explicitly exercise egressPlane=ON (default in production) with real SQLite
// UnifiedStore so proxy-mode Antigravity / rid-stamp / compress-anchor bugs are
// tested under exact production conditions.
process.env.BILI_ROLLOUT_EGRESS_PLANE = "1";

import { DatabaseSync } from "node:sqlite";
import { defaultConfig, type CoreMessage } from "acp-kernel";
import { startServer } from "../src/server.ts";
import type { ProxyOptions } from "../src/config.ts";
import { SessionStore, _setStoreForTest } from "../src/persist.ts";
import { _setForTest as setRegistryForTest } from "../src/registry.ts";
import { createGoogleAdapter } from "../src/loop/index.ts";

const MODEL_GOOGLE = "gemini-4-neon-high";
const MODEL_ANTHROPIC = "claude-test";

function extractFirstRef(text: string): string | null {
    const m = text.match(/\x3cacp\b[^\x3e]*\x3e(m\d{5})\x3c\/acp\x3e/);
    return m ? m[1]! : null;
}

function makeTempDir(prefix: string): string {
    return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function cleanupTempDir(dir: string): void {
    try {
        fs.rmSync(dir, { recursive: true, force: true });
    } catch {
        // Best-effort cleanup on Windows if SQLite WAL handle releases asynchronously.
    }
}

async function startTestProxy(opts: {
    dir: string;
    upstreamPort: number;
    models: Record<string, { context: number }>;
}): Promise<{ proxy: http.Server; store: SessionStore; port: number }> {
    const store = new SessionStore({ enabled: true, dir: opts.dir });
    _setStoreForTest(store);
    setRegistryForTest({});
    const cfg = defaultConfig(100_000);
    cfg.compress.minCompressRange = 2;
    cfg.preserveRecentTokens = 0;
    cfg.preserveRecentMessages = 2;
    const proxy = await startServer({
        port: 0,
        host: "127.0.0.1",
        upstream: `http://127.0.0.1:${opts.upstreamPort}`,
        routes: {
            [`http://127.0.0.1:${opts.upstreamPort}`]: { models: opts.models },
        },
        modelContextLimit: 100_000,
        kernelConfig: cfg,
        compress: { injectTool: true, injectNudge: true, blockOps: { enabled: true } },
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
    await once(proxy, "listening");
    const port = (proxy.address() as { port: number }).port;
    return { proxy, store, port };
}

function v1Body(convId: string, contents: Array<{ role: string; parts: Array<{ text: string }> }>, turnIdx: number): Record<string, unknown> {
    return {
        project: "aicode-consumers",
        requestId: `agent/${convId}/${turnIdx}`,
        model: MODEL_GOOGLE,
        userAgent: "antigravity",
        requestType: "agent",
        request: {
            contents,
            systemInstruction: {
                parts: [
                    {
                        text: `<user_information>\nCurrent Date: 2026-12-20\nConversation ID: ${convId}\n</user_information>`,
                    },
                ],
            },
            generationConfig: { maxOutputTokens: 4096 },
            sessionId: -123456789,
            tools: [],
        },
    };
}

function gSse(resp: Record<string, unknown>): string {
    return `data: ${JSON.stringify({ response: resp, traceId: "trace-1", metadata: {} })}\n\n`;
}

test("Google proxy (Antigravity v1internal) under egressPlane=ON keeps stable content-hash refs across turns, preserves folds, and avoids egress_flow churn", async () => {
    const dir = makeTempDir("bili-ag-egress-");
    const convId = "11112222-3333-4444-5555-666677778888";
    const calls: Array<Record<string, unknown>> = [];
    let callIdx = 0;

    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
            const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
            calls.push(parsed);
            callIdx += 1;
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (callIdx === 1) {
                res.end(gSse({
                    candidates: [{ index: 0, content: { role: "model", parts: [{ text: "reply-1" }] }, finishReason: "STOP" }],
                    usageMetadata: { promptTokenCount: 200, candidatesTokenCount: 10, totalTokenCount: 210 },
                }));
                return;
            }
            if (callIdx === 2) {
                // Turn 2 round 1: trigger compress on m00002..m00005 (middle turns, keeping protected opening m00001).
                res.end(gSse({
                    candidates: [{
                        index: 0,
                        content: {
                            role: "model",
                            parts: [{
                                functionCall: {
                                    id: "call_cmp_1",
                                    name: "compress",
                                    args: {
                                        content: "m00002\u2013m00005 Early turns\nSummarized early conversation turns 1 through 4 with all verbatim details preserved cleanly.",
                                    },
                                },
                            }],
                        },
                        finishReason: "STOP",
                    }],
                    usageMetadata: { promptTokenCount: 400, candidatesTokenCount: 30, totalTokenCount: 430 },
                }));
                return;
            }
            // Turn 2 round 2 & Turn 3: plain completion.
            res.end(gSse({
                candidates: [{ index: 0, content: { role: "model", parts: [{ text: `reply-${callIdx}` }] }, finishReason: "STOP" }],
                usageMetadata: { promptTokenCount: 250, candidatesTokenCount: 10, totalTokenCount: 260 },
            }));
        });
    });
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    const upPort = (upstream.address() as { port: number }).port;
    const { proxy, store, port } = await startTestProxy({
        dir,
        upstreamPort: upPort,
        models: { [MODEL_GOOGLE]: { context: 100_000 } },
    });

    try {
        const baseContents = [
            { role: "user", parts: [{ text: "Turn 0 opening goal " + "o".repeat(200) }] },
            { role: "model", parts: [{ text: "Turn 1 model unique-alpha-1 " + "a".repeat(2000) }] },
            { role: "user", parts: [{ text: "Turn 2 user unique-beta-2 " + "b".repeat(2000) }] },
            { role: "model", parts: [{ text: "Turn 3 model unique-gamma-3 " + "c".repeat(2000) }] },
            { role: "user", parts: [{ text: "Turn 4 user unique-delta-4 " + "d".repeat(2000) }] },
            { role: "model", parts: [{ text: "Turn 5 model keep-visible-5 " + "e".repeat(200) }] },
            { role: "user", parts: [{ text: "Turn 6 user recent-tail-6 " + "f".repeat(200) }] },
            { role: "model", parts: [{ text: "Turn 7 model recent-tail-7 " + "g".repeat(200) }] },
            { role: "user", parts: [{ text: "Turn 8 user recent-tail-8 " + "h".repeat(200) }] },
            { role: "model", parts: [{ text: "Turn 9 model recent-tail-9 " + "i".repeat(200) }] },
        ];

        // Turn 1
        const r1 = await fetch(`http://127.0.0.1:${port}/bili/http://127.0.0.1:${upPort}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(v1Body(convId, baseContents, 1)),
        });
        assert.equal(r1.status, 200);
        await r1.text();

        const turn1Contents = ((calls[0]!.request as Record<string, unknown>).contents as Array<{ parts: Array<{ text?: string }> }>);
        const refTurn1Msg0 = extractFirstRef(turn1Contents[0]!.parts[0]!.text ?? "");
        const refTurn1Msg5 = extractFirstRef(turn1Contents[5]!.parts[0]!.text ?? "");
        assert.equal(refTurn1Msg0, "m00001", "turn 1 msg 0 gets m00001");
        assert.equal(refTurn1Msg5, "m00006", "turn 1 msg 5 gets m00006");

        // Turn 2: client resends FULL untagged history + new user turn; upstream triggers compress.
        const turn2ContentsIn = [
            ...baseContents,
            { role: "user", parts: [{ text: "Turn 6 user please fold early history" }] },
        ];
        const r2 = await fetch(`http://127.0.0.1:${port}/bili/http://127.0.0.1:${upPort}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(v1Body(convId, turn2ContentsIn, 2)),
        });
        assert.equal(r2.status, 200);
        const r2Text = await r2.text();
        assert.ok(r2Text.includes("Compressed") && !r2Text.includes("Compression FAILED"), `same-turn compress must succeed, got: ${r2Text}`);
        assert.equal(calls.length, 3, "turn 2 executes compress and performs round-2 re-request");

        const turn2Round1Contents = ((calls[1]!.request as Record<string, unknown>).contents as Array<{ parts: Array<{ text?: string }> }>);
        assert.equal(
            extractFirstRef(turn2Round1Contents[0]!.parts[0]!.text ?? ""),
            "m00001",
            "turn 2 msg 0 MUST keep exact same ref m00001 (no per-turn rid re-minting)",
        );
        assert.equal(
            extractFirstRef(turn2Round1Contents[5]!.parts[0]!.text ?? ""),
            "m00006",
            "turn 2 msg 5 MUST keep exact same ref m00006",
        );

        // Turn 3: client resends FULL untagged history again — fold must STAY active and refs MUST stay stable.
        const turn3ContentsIn = [
            ...turn2ContentsIn,
            { role: "model", parts: [{ text: "reply-3" }] },
            { role: "user", parts: [{ text: "Turn 8 user follow up" }] },
        ];
        const r3 = await fetch(`http://127.0.0.1:${port}/bili/http://127.0.0.1:${upPort}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(v1Body(convId, turn3ContentsIn, 3)),
        });
        assert.equal(r3.status, 200);
        await r3.text();
        assert.equal(calls.length, 4);

        const turn3Serialized = JSON.stringify((calls[3]!.request as Record<string, unknown>).contents);
        assert.ok(
            !turn3Serialized.includes("unique-alpha-1") && !turn3Serialized.includes("unique-delta-4"),
            "folded messages must stay folded across subsequent untagged proxy resends",
        );
        assert.ok(
            turn3Serialized.includes("Summarized early conversation turns 1 through 4"),
            "fold summary must remain visible on turn 3",
        );
        assert.ok(
            turn3Serialized.includes("m00006") && turn3Serialized.includes("keep-visible-5"),
            "unfolded message 5 must keep its original m00006 ref on turn 3",
        );

        // Verify egress_flow did NOT accumulate churn rows for this proxy Google session.
        const dbPath = path.join(dir, "index.db");
        const db = new DatabaseSync(dbPath, { readOnly: true });
        try {
            const row = db.prepare("SELECT COUNT(*) AS c FROM egress_flow WHERE session_id = ?").get(convId) as { c: number };
            assert.equal(row.c, 0, "proxy-mode Google session must not churn egress_flow rows");
        } finally {
            db.close();
        }
    } finally {
        proxy.closeAllConnections?.();
        upstream.closeAllConnections?.();
        await new Promise<void>((r) => proxy.close(() => r()));
        await new Promise<void>((r) => upstream.close(() => r()));
        await store.flushAll();
        cleanupTempDir(dir);
    }
});

test("Anthropic egressPlane=ON: stampEgressRids does not break resolvedOriginalMessages — same-turn compress anchors cleanly", async () => {
    const dir = makeTempDir("bili-anth-stamp-");
    const calls: Array<Record<string, unknown>> = [];
    let callIdx = 0;

    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
            const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
            calls.push(parsed);
            callIdx += 1;
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (callIdx === 1) {
                const toolInput = JSON.stringify({
                    content: "m00002\u2013m00005 Folded range\nSummary of messages 2 through 5 captured cleanly with full details for anchoring validation.",
                });
                res.end([
                    `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "msg_1", type: "message", role: "assistant", content: [], model: MODEL_ANTHROPIC, stop_reason: null, usage: { input_tokens: 300, output_tokens: 1 } } })}\n\n`,
                    `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "tool_use", id: "toolu_cmp_1", name: "compress", input: {} } })}\n\n`,
                    `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: toolInput } })}\n\n`,
                    `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n\n`,
                    `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "tool_use", stop_sequence: null }, usage: { output_tokens: 25 } })}\n\n`,
                    `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
                ].join(""));
                return;
            }
            res.end([
                `event: message_start\ndata: ${JSON.stringify({ type: "message_start", message: { id: "msg_2", type: "message", role: "assistant", content: [], model: MODEL_ANTHROPIC, stop_reason: null, usage: { input_tokens: 120, output_tokens: 1 } } })}\n\n`,
                `event: content_block_start\ndata: ${JSON.stringify({ type: "content_block_start", index: 0, content_block: { type: "text", text: "" } })}\n\n`,
                `event: content_block_delta\ndata: ${JSON.stringify({ type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "COMPRESS-ANCHORED-OK" } })}\n\n`,
                `event: content_block_stop\ndata: ${JSON.stringify({ type: "content_block_stop", index: 0 })}\n\n`,
                `event: message_delta\ndata: ${JSON.stringify({ type: "message_delta", delta: { stop_reason: "end_turn", stop_sequence: null }, usage: { output_tokens: 5 } })}\n\n`,
                `event: message_stop\ndata: ${JSON.stringify({ type: "message_stop" })}\n\n`,
            ].join(""));
        });
    });
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    const upPort = (upstream.address() as { port: number }).port;
    const { proxy, store, port } = await startTestProxy({
        dir,
        upstreamPort: upPort,
        models: { [MODEL_ANTHROPIC]: { context: 100_000 } },
    });

    try {
        const res = await fetch(`http://127.0.0.1:${port}/bili/http://127.0.0.1:${upPort}/v1/messages`, {
            method: "POST",
            headers: {
                "content-type": "application/json",
                "x-api-key": "test",
                "x-acp-session": "anth-stamp-anchor-test",
            },
            body: JSON.stringify({
                model: MODEL_ANTHROPIC,
                max_tokens: 1024,
                stream: true,
                messages: [
                    { role: "user", content: "msg-0-opening-goal " + "o".repeat(200) },
                    { role: "assistant", content: "msg-1-secret-alpha " + "x".repeat(2000) },
                    { role: "user", content: "msg-2-secret-beta " + "y".repeat(2000) },
                    { role: "assistant", content: "msg-3-secret-gamma " + "z".repeat(2000) },
                    { role: "user", content: "msg-4-secret-delta " + "w".repeat(2000) },
                    { role: "assistant", content: "msg-5-keep-live" },
                    { role: "user", content: "msg-6-keep-live" },
                    { role: "assistant", content: "msg-7-keep-live" },
                    { role: "user", content: "msg-8-keep-live" },
                    { role: "assistant", content: "msg-9-keep-live" },
                    { role: "user", content: "msg-10-keep-live" },
                ],
            }),
        });
        assert.equal(res.status, 200);
        const sseOut = await res.text();
        assert.ok(sseOut.includes("COMPRESS-ANCHORED-OK"), `expected round-2 completion, got: ${sseOut}`);
        assert.ok(sseOut.includes("Compressed") && !sseOut.includes("Compression FAILED"), `compress must anchor against stamped r<rid> originals, got: ${sseOut}`);
        assert.equal(calls.length, 2, "must execute round-2 re-request after successful compress");
        const round2Body = JSON.stringify(calls[1]!.messages);
        assert.ok(!round2Body.includes("msg-1-secret-alpha"), "folded message 1 must be omitted on round 2");
        assert.ok(round2Body.includes("Summary of messages 2 through 5"), "fold summary must appear on round 2");
    } finally {
        proxy.closeAllConnections?.();
        upstream.closeAllConnections?.();
        await new Promise<void>((r) => proxy.close(() => r()));
        await new Promise<void>((r) => upstream.close(() => r()));
        await store.flushAll();
        cleanupTempDir(dir);
    }
});

test("Google adapter buildRequest appends minimal user turn iff contents ends with role=model (#5220 400 guard)", () => {
    const adapter = createGoogleAdapter({}, "sys", undefined, MODEL_GOOGLE);

    // Case 1: #5220 failed-only recovery receipt leaves trailing assistant message.
    const trailingModelMsgs: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "do the task" },
        { id: "acp_loop_r1_rcpt", role: "assistant", contentType: "text", text: " ❌ [ACP] Compression FAILED: bad range\n" },
    ];
    const req1 = adapter.buildRequest(trailingModelMsgs, "", { contents: [] }) as { contents: Array<{ role: string; parts: Array<{ text?: string }> }> };
    assert.equal(req1.contents.length, 3);
    assert.equal(req1.contents[1]!.role, "model");
    assert.equal(req1.contents[2]!.role, "user");
    assert.equal(req1.contents[2]!.parts[0]!.text, "Continue.");

    // Case 2: normal tool-result round ends with role=user (functionResponse) — untouched.
    const normalToolMsgs: CoreMessage[] = [
        { id: "u1", role: "user", contentType: "text", text: "check status" },
        { id: "a1", role: "assistant", contentType: "tool-call", toolName: "acp_status", toolCallId: "c1", text: "{}" },
        { id: "t1", role: "tool", contentType: "tool-result", toolName: "acp_status", toolCallId: "c1", text: "ok" },
    ];
    const req2 = adapter.buildRequest(normalToolMsgs, "", { contents: [] }) as { contents: Array<{ role: string }> };
    assert.equal(req2.contents.length, 3, "normal user/tool-ending request must not gain an extra Continue turn");
    assert.equal(req2.contents[2]!.role, "user");
});

test("Google v1internal #5220 failed-only compress recovery receipt never ends with role=model and avoids upstream 400", async () => {
    const dir = makeTempDir("bili-google-5220-");
    const convId = "99998888-7777-6666-5555-444433332222";
    const calls: Array<Record<string, unknown>> = [];
    let callIdx = 0;

    const upstream = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
            const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Record<string, unknown>;
            calls.push(parsed);
            callIdx += 1;
            const reqInner = parsed.request as { contents?: Array<{ role?: string }> };
            const lastRole = reqInner.contents?.[reqInner.contents.length - 1]?.role;
            // Enforce real Gemini / CloudCode constraint: requests ending with a model turn 400.
            if (lastRole === "model") {
                res.writeHead(400, { "content-type": "application/json" });
                res.end(JSON.stringify({
                    error: {
                        code: 400,
                        message: "Requests ending with a model turn are not supported.",
                        status: "INVALID_ARGUMENT",
                    },
                }));
                return;
            }
            res.writeHead(200, { "content-type": "text/event-stream" });
            if (callIdx === 1) {
                // Intentionally bad ref triggers #5220 failed-only recovery receipt re-request.
                res.end(gSse({
                    candidates: [{
                        index: 0,
                        content: {
                            role: "model",
                            parts: [{
                                functionCall: {
                                    id: "call_bad_cmp",
                                    name: "compress",
                                    args: { content: "m99990\u2013m99995 Bad\nAttempted compression on nonexistent refs." },
                                },
                            }],
                        },
                        finishReason: "STOP",
                    }],
                    usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 20, totalTokenCount: 120 },
                }));
                return;
            }
            res.end(gSse({
                candidates: [{ index: 0, content: { role: "model", parts: [{ text: "RECOVERED-WITHOUT-400" }] }, finishReason: "STOP" }],
                usageMetadata: { promptTokenCount: 120, candidatesTokenCount: 10, totalTokenCount: 130 },
            }));
        });
    });
    await new Promise<void>((r) => upstream.listen(0, "127.0.0.1", r));
    const upPort = (upstream.address() as { port: number }).port;
    const { proxy, store, port } = await startTestProxy({
        dir,
        upstreamPort: upPort,
        models: { [MODEL_GOOGLE]: { context: 100_000 } },
    });

    try {
        const res = await fetch(`http://127.0.0.1:${port}/bili/http://127.0.0.1:${upPort}/v1internal:streamGenerateContent?alt=sse`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify(v1Body(convId, [{ role: "user", parts: [{ text: "please continue" }] }], 1)),
        });
        assert.equal(res.status, 200);
        const text = await res.text();
        assert.ok(text.includes("RECOVERED-WITHOUT-400"), `model recovery response must succeed without 400, got: ${text}`);
        assert.equal(calls.length, 2, "must perform exactly one #5220 recovery re-request");
        const retryContents = ((calls[1]!.request as { contents: Array<{ role: string; parts: Array<{ text?: string }> }> }).contents);
        assert.equal(retryContents[retryContents.length - 1]!.role, "user", "retry request must end with a user turn");
        assert.equal(retryContents[retryContents.length - 2]!.role, "model", "preceding turn carries the assistant failure receipt");
        assert.ok(
            (retryContents[retryContents.length - 2]!.parts[0]!.text ?? "").includes("Compression FAILED"),
            "assistant receipt must carry the failure marker",
        );
    } finally {
        proxy.closeAllConnections?.();
        upstream.closeAllConnections?.();
        await new Promise<void>((r) => proxy.close(() => r()));
        await new Promise<void>((r) => upstream.close(() => r()));
        await store.flushAll();
        cleanupTempDir(dir);
    }
});
