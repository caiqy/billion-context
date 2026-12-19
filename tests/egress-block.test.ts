/**
 * #7577: egress block flow/state — the block canonical history + materialized
 * live view (7773: the B base row is retired; reap = a D row carrying the
 * terminal snapshot; the state row is physically deleted).
 * Tests pin the CONTRACT:
 *   - replay determinism: same op sequence → same block set, always;
 *   - the three row types (I born, U state-change, D terminal with a full
 *     final snapshot) and their payload shapes;
 *   - point fork: 4-table copy preserves op_seq/rid, child inherits
 *     parent number space;
 *   - kstate sidecar: bounded residual snapshot at row-write time;
 *   - reap semantics: terminal D row (snapshot reaped=true) + physical state
 *     delete, instead of an UPDATE or an UPDATE-with-reaped-flag;
 *   - diffBlockSet: I for new, U for changed, D for live→gone.
 */

import { test } from "node:test";
import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { openSqliteDatabase } from "../src/storage/driver.ts";
import { migrateSchema } from "../src/storage/schema.ts";
import { UnifiedStore } from "../src/storage/store.ts";
import { planIngest, type LegacySessionLike } from "../src/storage/ingest.ts";
import {
    egressBlockAppend,
    egressBlockLastKstate,
    egressBlockView,
    egressBlockReplay,
    egressPointFork,
    diffBlockSet,
    rebuildEgressKstateOverlay,
    remintBindingsChangedInResidual,
    serializeKstateResidual,
    serializeKstateResidualFromKstateJson,
    EgressBlockCorruptError,
    type EgressBlockOp,
    type EgressBlockSnapshot,
} from "../src/storage/egress-block.ts";
import { egressAppendTurn, egressStateView, egressStateAt, egressRowHighWater, egressMessageHighWater, EgressConcurrentWriteError } from "../src/storage/egress-state.ts";
import { egressAppendFoldTurn } from "../src/storage/egress-fold.ts";
import { recordEgressTurn, type EgressOpLogStore } from "../src/storage/egress-record.ts";
import { createCore, createInitialState, defaultConfig, type CompressionBlock, type CompressionState, type CoreMessage } from "acp-kernel";

process.env.BILI_PERSIST_ZSTD = "0";
const hermetic = fs.mkdtempSync(path.join(os.tmpdir(), "bili-egress-block-hermetic-"));
process.env.BILI_CONFIG_FILE = path.join(hermetic, "no-config.json");
process.env.BILI_STORAGE_UNIFIED = "legacy";

interface Harness {
    db: ReturnType<typeof openSqliteDatabase>["db"];
    dir: string;
}

function open(): Harness {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bili-egress-block-"));
    const { db } = openSqliteDatabase(path.join(dir, "index.db"));
    migrateSchema(db);
    return { db, dir };
}

function close(h: Harness): void {
    h.db.close();
    try {
        fs.rmSync(h.dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 });
    } catch { /* leaked temp dir on a Windows runner is harmless */ }
}

const snap = (over: Partial<EgressBlockSnapshot> = {}): EgressBlockSnapshot => ({
    tier: 1,
    startMsgid: "m00001",
    startSeq: 1,
    endMsgid: "m00005",
    endSeq: 5,
    supersedesBlockId: null,
    active: true,
    reaped: false,
    one: JSON.stringify({ text: "one-line summary", count: 3 }),
    full: JSON.stringify({ text: "full block content", count: 5 }),
    ...over,
});

test("replay determinism: I/U op sequence → same block set", () => {
    const H = open();
    try {
        const S = "sess-1";
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap() },
            { type: "I", blockId: "b2", snapshot: snap({ tier: 2, startMsgid: "m00006", startSeq: 6, endMsgid: "m00010", endSeq: 10 }) },
        ], null, 1_000);
        egressBlockAppend(H.db, S, [
            { type: "U", blockId: "b1", snapshot: snap({ active: false, supersedesBlockId: "b2" }) },
        ], null, 2_000);
        const view = egressBlockView(H.db, S);
        assert.equal(view.size, 2);
        assert.equal(view.get("b1")!.active, false);
        assert.equal(view.get("b1")!.supersedesBlockId, "b2");
        assert.equal(view.get("b2")!.active, true);
        // replay at op_seq 2 (after first append: b1@1, b2@2)
        const r1 = egressBlockReplay(H.db, S, 2);
        assert.equal(r1.blocks.size, 2);
        assert.equal(r1.blocks.get("b1")!.active, true);
        // replay at op_seq 3 (after second append: b1 U@3)
        const r2 = egressBlockReplay(H.db, S, 3);
        assert.equal(r2.blocks.size, 2);
        assert.equal(r2.blocks.get("b1")!.active, false);
    } finally { close(H); }
});

test("reap = terminal D row with the full final snapshot; the state row is physically deleted (7773)", () => {
    const H = open();
    try {
        const S = "sess-1";
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap() },
            { type: "I", blockId: "b2", snapshot: snap({ tier: 2 }) },
        ], null, 1_000);
        // reap b1: the D row carries the terminal snapshot (reaped=true)
        egressBlockAppend(H.db, S, [
            { type: "D", blockId: "b1", snapshot: snap({ reaped: true, active: false }) },
        ], null, 2_000);
        // the live view loses the block — it is deleted, not flagged
        const after = egressBlockView(H.db, S);
        assert.equal(after.size, 1);
        assert.equal(after.has("b1"), false);
        assert.equal(after.get("b2")!.active, true);
        // the flow keeps both rows (append-only): I@1, I@2, D@3
        const rows = H.db.prepare("SELECT row_type FROM egress_block_flow WHERE session_id = ? ORDER BY op_seq").all(S) as { row_type: string }[];
        assert.deepEqual(rows.map((r) => r.row_type), ["I", "I", "D"]);
        // replay sees the block only before the D
        const before = egressBlockReplay(H.db, S, 2);
        assert.equal(before.blocks.has("b1"), true);
        const atD = egressBlockReplay(H.db, S, 3);
        assert.equal(atD.blocks.has("b1"), false);
        assert.equal(atD.blocks.get("b2")!.active, true);
        // the D row's payload carries the terminal snapshot
        const dRow = H.db.prepare("SELECT block_id, payload FROM egress_block_flow WHERE session_id = ? AND row_type = 'D'").get(S) as { block_id: string; payload: string };
        const parsed = JSON.parse(dRow.payload);
        assert.equal(dRow.block_id, "b1");
        assert.equal(parsed.reaped, true);
        assert.equal(parsed.tier, 1, "the D row's payload carries the full final snapshot, not a marker");
    } finally { close(H); }
});

test("point fork: the block set aligns to the FLOW watermark via flow_op_seq (dual clocks)", () => {
    const H = open();
    try {
        const P = "parent";
        // flow point 1
        egressAppendTurn(H.db, P, [
            { type: "I", rid: 1, msgid: "m00001", after: null, tokens: 3, typeTag: "text", bytes: "a" },
        ], 1_000, { baseSeq: 0 });
        // block born — its flow_op_seq pointer is 1 (flow's MAX at write time)
        egressBlockAppend(H.db, P, [
            { type: "I", blockId: "b1", snapshot: snap() },
        ], null, 1_500);
        // flow point 2
        egressAppendTurn(H.db, P, [
            { type: "I", rid: 2, msgid: "m00002", after: 1, tokens: 4, typeTag: "text", bytes: "b" },
        ], 2_000, { baseSeq: 1 });
        // block updated at flow point 2
        egressBlockAppend(H.db, P, [
            { type: "U", blockId: "b1", snapshot: snap({ active: false }) },
        ], null, 2_500);
        // pointer sanity: I row → 1, U row → 2
        const ptrs = H.db.prepare("SELECT row_type, flow_op_seq FROM egress_block_flow WHERE session_id = ? ORDER BY op_seq").all(P) as { row_type: string; flow_op_seq: number }[];
        assert.deepEqual(ptrs.map((r) => [r.row_type, r.flow_op_seq]), [["I", 1], ["U", 2]]);
        // fork at FLOW watermark 1 → only the I row is in scope (flow_op_seq <= 1)
        egressPointFork(H.db, P, "child", 1);
        const childView = egressBlockView(H.db, "child");
        assert.equal(childView.size, 1);
        assert.equal(childView.get("b1")!.active, true);
        // fork-to-now at FLOW watermark 2 (parent's flow MAX) → includes the U
        egressPointFork(H.db, P, "child2", 2);
        assert.equal(egressBlockView(H.db, "child2").get("b1")!.active, false);
        // the child's block clock is ITS OWN: it inherited block op 1, so the
        // next append numbers op 2 in the child's space (independent of the
        // parent's block clock position)
        egressBlockAppend(H.db, "child", [
            { type: "I", blockId: "b2", snapshot: snap({ tier: 2 }) },
        ], null, 3_000);
        assert.equal(egressBlockView(H.db, "child").size, 2);
    } finally { close(H); }
});

test("fork-to-now: the child inherits the parent's four tables verbatim (a)", () => {
    const H = open();
    try {
        const P = "parent-a";
        // two message turns (flow ops 1, 2)
        egressAppendTurn(H.db, P, [
            { type: "I", rid: 1, msgid: "m00001", after: null, tokens: 3, typeTag: "text", bytes: "hello" },
        ], 1_000, { baseSeq: 0 });
        egressAppendTurn(H.db, P, [
            { type: "I", rid: 2, msgid: "m00002", after: 1, tokens: 4, typeTag: "text", bytes: "there" },
        ], 2_000, { baseSeq: 1 });
        // a block birth (block op 1 on the block's OWN clock; flow_op_seq 2)
        egressBlockAppend(H.db, P, [{ type: "I", blockId: "blk_1", snapshot: snap() }], null, 3_000);
        // a fold: delete both messages → compaction in the same write
        egressAppendTurn(H.db, P, [
            { type: "D", start: 1, end: 2 },
        ], 4_000, { baseSeq: 2 });

        // The FLOW clock is the reference clock for fork watermarks (dual
        // clocks) — the block table's own op_seq space is self-contained.
        const parentMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS m FROM egress_flow WHERE session_id = ?").get(P) as { m: number }).m;
        const C = "child-a";
        egressPointFork(H.db, P, C, parentMax);

        // every one of the four tables is byte-identical to the parent's
        for (const [table, cols] of [
            ["egress_flow", "op_seq, row_type, rid, msgid, payload, bytes, created_at"],
            ["egress_block_flow", "op_seq, flow_op_seq, row_type, block_id, payload, kstate_json, created_at"],
            ["egress_state", "rid, msgid, pos, tokens, type, role, ts, sys_in, bytes, created_at"],
            ["egress_block_state", "block_id, pos, op_seq, flow_op_seq, payload, created_at"],
        ] as const) {
            const q = (id: string) => H.db.prepare(`SELECT ${cols} FROM ${table} WHERE session_id = ? ORDER BY 1, 2`).all(id);
            assert.deepEqual(q(C), q(P));
        }
        // the child continues the FLOW clock past the parent's high water
        egressAppendTurn(H.db, C, [
            { type: "I", rid: 3, msgid: "m00009", after: null, tokens: 2, typeTag: "text", bytes: "after fork" },
        ], 9_000, { baseSeq: parentMax });
        const childMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS m FROM egress_flow WHERE session_id = ?").get(C) as { m: number }).m;
        assert.equal(childMax, parentMax + 1);
        assert.equal(egressBlockView(H.db, C).get("blk_1")!.active, true);

        // a TRUE point fork (wm < flow high water) replays: tables truncated
        // at the FLOW watermark; block rows align via flow_op_seq. Use a
        // separate non-folded parent so the watermark lands before the fold
        // and the flow rows 1,2 are still the fork's source.
        const P2 = "parent-a2";
        egressAppendTurn(H.db, P2, [
            { type: "I", rid: 1, msgid: "m00001", after: null, tokens: 3, typeTag: "text", bytes: "hello" },
        ], 1_000, { baseSeq: 0 });
        egressAppendTurn(H.db, P2, [
            { type: "I", rid: 2, msgid: "m00002", after: 1, tokens: 4, typeTag: "text", bytes: "there" },
        ], 2_000, { baseSeq: 1 });
        // blk_1's flow_op_seq pointer is 2 — it "exists at flow point 2"
        egressBlockAppend(H.db, P2, [{ type: "I", blockId: "blk_1", snapshot: snap() }], null, 3_000);
        const C2 = "child-a-point";
        egressPointFork(H.db, P2, C2, 1); // at flow point 1, before the block's flow point
        assert.equal((H.db.prepare("SELECT COUNT(*) AS c FROM egress_flow WHERE session_id = ?").get(C2) as { c: number }).c, 1);
        assert.equal((H.db.prepare("SELECT COUNT(*) AS c FROM egress_block_flow WHERE session_id = ?").get(C2) as { c: number }).c, 0, "the block's flow point is 2, past wm=1");
        // at flow point 2 the block IS in scope
        const C3 = "child-a-point2";
        egressPointFork(H.db, P2, C3, 2);
        assert.equal((H.db.prepare("SELECT COUNT(*) AS c FROM egress_block_flow WHERE session_id = ?").get(C3) as { c: number }).c, 1);
    } finally { close(H); }
});

test("interleave regression (the review-critical bug): flow stays DENSE when message and block ops alternate", () => {
    const H = open();
    try {
        const S = "sess-interleave";
        // turn 1: two messages
        egressAppendTurn(H.db, S, [
            { type: "I", rid: 1, msgid: "m00001", after: null, tokens: 3, typeTag: "text", bytes: "a" },
            { type: "I", rid: 2, msgid: "m00002", after: 1, tokens: 4, typeTag: "text", bytes: "b" },
        ], 1_000, { baseSeq: 0 });
        // a fold turn lands a block at SAVE time (production write order:
        // message rows at prepare, block rows at save)
        egressBlockAppend(H.db, S, [{ type: "I", blockId: "blk_1", snapshot: snap() }], null, 1_500);
        // turn 2: a NEW message after the block rows — under the OLD shared
        // clock this row would have landed at op 4 (block took op 3), and
        // applyOps' density check (`op_seq === prevSeq + 1`) threw "jumps
        // from 2 to 4" on every subsequent egress read.
        egressAppendTurn(H.db, S, [
            { type: "I", rid: 3, msgid: "m00003", after: 2, tokens: 5, typeTag: "text", bytes: "c" },
        ], 2_000, { baseSeq: 2 });
        // ALL egress reads must work on the interleaved session — this is
        // exactly what broke in production (read threw, recoverEgressBase
        // truncated the just-written row every turn, the log froze).
        const view = egressStateView(H.db, S);
        assert.deepEqual(view.map((r) => r.msgid), ["m00001", "m00002", "m00003"]);
        const at2 = egressStateAt(H.db, S, 2);
        assert.deepEqual(at2.map((r) => r.msgid), ["m00001", "m00002"]);
        // the flow table itself is dense: 1,2,3 — the block rows never
        // consumed a flow number
        const seqs = (H.db.prepare("SELECT op_seq FROM egress_flow WHERE session_id = ? ORDER BY op_seq").all(S) as { op_seq: number }[]).map((r) => r.op_seq);
        assert.deepEqual(seqs, [1, 2, 3]);
        // the block table numbered ITSELF: its own op 1, flow pointer 2
        const blk = H.db.prepare("SELECT op_seq, flow_op_seq FROM egress_block_flow WHERE session_id = ?").get(S) as { op_seq: number; flow_op_seq: number };
        assert.equal(blk.op_seq, 1);
        assert.equal(blk.flow_op_seq, 2);
    } finally { close(H); }
});

test("corrupt: a gap in the block table's OWN op_seq is reported (density)", () => {
    const H = open();
    try {
        const S = "sess-block-density";
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap() },
        ], null, 1_000);
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b2", snapshot: snap({ tier: 2 }) },
        ], null, 2_000);
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b3", snapshot: snap({ tier: 3 }) },
        ], null, 3_000);
        // delete the MIDDLE block row (op 2) → a gap inside the replay
        // window (rows 1,3) that must be reported (the block flow is
        // append-only, so its own sequence is always dense; a gap means a
        // missing row)
        H.db.prepare("DELETE FROM egress_block_flow WHERE session_id = ? AND op_seq = 2").run(S);
        assert.throws(() => egressBlockReplay(H.db, S, 3), EgressBlockCorruptError);
    } finally { close(H); }
});

test("kstate sidecar: bounded residual snapshot at row-write time", () => {
    const H = open();
    try {
        const S = "sess-1";
        const kstate = JSON.stringify({ viewLatches: {}, stats: { requests: 1 } });
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap() },
        ], kstate, 1_000);
        const r = egressBlockReplay(H.db, S, 1);
        assert.equal(r.kstate, kstate);
    } finally { close(H); }
});

test("diffBlockSet: I for new, U for changed, D for live→gone (snapshot reaped=true)", () => {
    const prev = new Map<string, EgressBlockSnapshot>();
    const next = new Map<string, EgressBlockSnapshot>();
    prev.set("b1", snap());
    prev.set("b2", snap({ tier: 2 }));
    next.set("b1", snap({ active: false })); // changed
    next.set("b3", snap({ tier: 3 })); // new
    // b2 is gone (live→gone)
    const ops = diffBlockSet(prev, next);
    const byBlock = new Map(ops.map((o) => [o.blockId, o]));
    assert.equal(byBlock.get("b1")!.type, "U");
    assert.equal(byBlock.get("b1")!.snapshot.active, false);
    assert.equal(byBlock.get("b3")!.type, "I");
    assert.equal(byBlock.get("b2")!.type, "D");
    assert.equal(byBlock.get("b2")!.snapshot.reaped, true);
    assert.equal(byBlock.get("b2")!.snapshot.tier, 2, "the D snapshot is the full final state of the block");
});

test("diffBlockSet: a refold that changes only its summary emits U", () => {
    const block = (summary: string, runId: string): CompressionBlock => ({
        blockId: "b1",
        runId,
        tier: 1,
        summary,
        directMessageIds: ["a", "b"],
        effectiveMessageIds: ["a", "b"],
        directBlockIds: [],
        compressedTokens: 20,
        createdAt: 1_000,
        survivedCount: 0,
        generation: "young",
        active: true,
    });
    const prev = new Map<string, EgressBlockSnapshot>([["b1", snap({
        summaryText: "first summary",
        runId: "run-1",
        effectiveMessageIds: ["a", "b"],
        block: block("first summary", "run-1"),
    })]]);
    const next = new Map<string, EgressBlockSnapshot>([["b1", snap({
        summaryText: "refolded summary",
        runId: "run-2",
        effectiveMessageIds: ["a", "b"],
        block: block("refolded summary", "run-2"),
    })]]);

    const ops = diffBlockSet(prev, next);
    assert.equal(ops.length, 1);
    assert.equal(ops[0]!.type, "U");
    assert.equal(ops[0]!.blockId, "b1");
    assert.equal(ops[0]!.snapshot.summaryText, "refolded summary");
});

test("corrupt: duplicate I throws", () => {
    const H = open();
    try {
        const S = "sess-1";
        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap() },
        ], null, 1_000);
        assert.throws(() => {
            egressBlockAppend(H.db, S, [
                { type: "I", blockId: "b1", snapshot: snap() },
            ], null, 2_000);
        }, EgressBlockCorruptError);
    } finally { close(H); }
});

test("corrupt: U on missing target throws", () => {
    const H = open();
    try {
        const S = "sess-1";
        assert.throws(() => {
            egressBlockAppend(H.db, S, [
                { type: "U", blockId: "b1", snapshot: snap() },
            ], null, 1_000);
        }, EgressBlockCorruptError);
    } finally { close(H); }
});

test("corrupt: D on missing target throws", () => {
    const H = open();
    try {
        const S = "sess-1";
        assert.throws(() => {
            egressBlockAppend(H.db, S, [
                { type: "D", blockId: "b1", snapshot: snap({ reaped: true }) },
            ], null, 1_000);
        }, EgressBlockCorruptError);
    } finally { close(H); }
});

test("P0-4 / P0-B / P2-2: atomic versioned K residual events preserve stale-baseSeq atomicity, point-fork replayability, zero-block persistence, and lossless binding pruning", () => {
    const H = open();
    try {
        const makeStore = (): EgressOpLogStore => ({
            egressStateView: (sid) => egressStateView(H.db, sid),
            egressStateViewAt: (sid, x) => egressStateAt(H.db, sid, x),
            egressStateMaxSeq: (sid) => egressRowHighWater(H.db, sid),
            egressStateMaxRid: (sid) => egressMessageHighWater(H.db, sid),
            egressAppendTurn: (sid, ops, baseSeq, nowMs) => egressAppendTurn(H.db, sid, ops, nowMs, { baseSeq }),
            egressAppendFold: (sid, ops, baseSeq, nowMs, block) => egressAppendFoldTurn(H.db, sid, ops, nowMs, { baseSeq }, block),
            egressFlowWalkBack: () => null,
            egressStateTruncateAfter: () => 0,
            egressBlockView: (sid) => egressBlockView(H.db, sid),
            egressBlockLastKstate: (sid) => egressBlockLastKstate(H.db, sid),
            egressBlockAppendOps: (sid, ops, kstateJson, nowMs) => egressBlockAppend(H.db, sid, ops, kstateJson, nowMs),
        });
        const store = makeStore();

        const S = "sess-remint-residual";
        const stateWithBinding = createInitialState();
        stateWithBinding.messageRefs.byRaw["h_aaaaaaaaaaaaaaaa_1"] = "m00002";
        stateWithBinding.messageRefs.byRef["m00002"] = "h_aaaaaaaaaaaaaaaa_1";
        stateWithBinding.remintBindings = {
            "h_aaaaaaaaaaaaaaaa": "h_aaaaaaaaaaaaaaaa_1",
            "h_deaddeaddeaddead": "h_deaddeaddeaddead_1", // unreferenced -> pruned by serializer
        };
        const kstateTurn1 = serializeKstateResidual(stateWithBinding);
        const parsedTurn1 = JSON.parse(kstateTurn1) as { remintBindings?: Record<string, string> };
        assert.deepEqual(parsedTurn1.remintBindings, {
            "h_aaaaaaaaaaaaaaaa": "h_aaaaaaaaaaaaaaaa_1",
        });

        egressBlockAppend(H.db, S, [
            { type: "I", blockId: "b1", snapshot: snap({ active: false }) },
        ], kstateTurn1, 1_000);

        const stateCleared = createInitialState();
        const kstateTurn2 = serializeKstateResidual(stateCleared);
        const prevKstate = egressBlockLastKstate(H.db, S);
        assert.equal(remintBindingsChangedInResidual(prevKstate, kstateTurn2), true);

        // Emit append-only K residual event so cold reload sees cleared bindings.
        egressBlockAppend(H.db, S, [{ type: "K" }], kstateTurn2, 2_000);

        const replay = egressBlockReplay(H.db, S, 2);
        const overlay = rebuildEgressKstateOverlay(replay, []);
        assert.ok("remintBindings" in overlay, "overlay must explicitly set remintBindings key to clear stale column values");
        assert.equal(overlay["remintBindings"], undefined);

        // P2-A: empty live view + empty blocks must prune orphaned bindings from sidecar.
        const orphanOverlay = rebuildEgressKstateOverlay(
            { blocks: new Map(), kstate: JSON.stringify({ remintBindings: { h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1" } }) },
            [],
        );
        assert.equal(orphanOverlay["remintBindings"], undefined, "orphaned bindings must be pruned when authoritative view and blocks are both empty");

        // P0-B: lossless persistence of >128 live bindings (no destructive 128-entry hard cap).
        const many = createInitialState();
        const bindings: Record<string, string> = {};
        for (let i = 0; i < 200; i++) {
            const base = `h_${String(i).padStart(16, "0")}`;
            const target = `${base}_1`;
            bindings[base] = target;
            many.messageRefs.byRaw[target] = `m${String(i + 1).padStart(5, "0")}`;
        }
        many.remintBindings = bindings;
        const lossless = JSON.parse(serializeKstateResidual(many)) as { remintBindings?: Record<string, string> };
        assert.equal(Object.keys(lossless.remintBindings ?? {}).length, 200, "all 200 live disambiguation bindings must survive losslessly");

        // P0-4 Counterexample A (stale baseSeq atomicity via REAL recordEgressTurn -> egressAppendFoldTurn):
        const SStale = "sess-p04-stale";
        egressAppendTurn(H.db, SStale, [
            { type: "I", rid: 1, after: null, msgid: "", tokens: 5, typeTag: "text", role: "user", bytes: JSON.stringify({ id: "h_aaaaaaaaaaaaaaaa_1", role: "user", contentType: "text", text: "a1" }) },
        ], 1_000, { baseSeq: 0 });
        egressBlockAppend(H.db, SStale, [{ type: "I", blockId: "b1", snapshot: snap({ active: true }) }], kstateTurn1, 1_000);
        egressBlockAppend(H.db, SStale, [{ type: "D", blockId: "b1", snapshot: snap({ reaped: true }) }], kstateTurn1, 2_000);
        assert.equal(egressBlockView(H.db, SStale).size, 0);
        const beforeMaxBlockOp = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(SStale) as { mx: number }).mx;
        assert.throws(() => {
            recordEgressTurn({
                store,
                sessionId: SStale,
                prev: egressStateView(H.db, SStale),
                conversation: [
                    { id: "h_aaaaaaaaaaaaaaaa_1", role: "user", contentType: "text", text: "a1" },
                    { id: "h_bbbbbbbbbbbbbbbb", role: "user", contentType: "text", text: "b" },
                ],
                systemText: undefined,
                blockLedger: { state: createInitialState(), blockContents: new Map() },
                baseSeq: 0, // intentionally stale (actual flow op_seq is 1)
                nowMs: 3_000,
            });
        }, EgressConcurrentWriteError);
        const afterMaxBlockOp = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(SStale) as { mx: number }).mx;
        assert.equal(afterMaxBlockOp, beforeMaxBlockOp, "stale baseSeq failure must NOT append any block/K row");
        const staleAfterOverlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, SStale, afterMaxBlockOp),
            egressStateView(H.db, SStale),
        );
        assert.deepEqual(staleAfterOverlay["remintBindings"], { h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1" }, "stale baseSeq failure must preserve existing remintBindings untouched");

        // P0-4 Counterexample B (historical watermark point-fork determinism before & after zero-block clear):
        const wm1 = egressRowHighWater(H.db, SStale);
        egressPointFork(H.db, SStale, "child-wm1-before", wm1);
        const c1BlockMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get("child-wm1-before") as { mx: number }).mx;
        const c1Overlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, "child-wm1-before", c1BlockMax),
            egressStateView(H.db, "child-wm1-before"),
        );
        // Now commit message B + explicit clear with current baseSeq (wm1).
        recordEgressTurn({
            store,
            sessionId: SStale,
            prev: egressStateView(H.db, SStale),
            conversation: [
                { id: "h_aaaaaaaaaaaaaaaa_1", role: "user", contentType: "text", text: "a1" },
                { id: "h_bbbbbbbbbbbbbbbb", role: "user", contentType: "text", text: "b" },
            ],
            systemText: undefined,
            blockLedger: { state: createInitialState(), blockContents: new Map() },
            baseSeq: wm1,
            nowMs: 4_000,
        });
        // Latest replay at wm2 sees cleared bindings.
        const wm2BlockMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(SStale) as { mx: number }).mx;
        const wm2Overlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, SStale, wm2BlockMax),
            egressStateView(H.db, SStale),
        );
        assert.equal(wm2Overlay["remintBindings"], undefined, "watermark 2 must see cleared remintBindings");
        // Second point-fork at wm1 MUST match child1 byte-for-byte!
        egressPointFork(H.db, SStale, "child-wm1-after", wm1);
        const c2BlockMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get("child-wm1-after") as { mx: number }).mx;
        const c2Overlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, "child-wm1-after", c2BlockMax),
            egressStateView(H.db, "child-wm1-after"),
        );
        assert.deepEqual(c2Overlay["remintBindings"], c1Overlay["remintBindings"], "point-fork at wm1 before and after wm2 clear must yield identical remintBindings");
        assert.deepEqual(c2Overlay["remintBindings"], { h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1" });

        // P0-4 Counterexample C (brand-new zero-block session with ZERO prior block rows):
        const SNever = "sess-p04-never-had-blocks";
        recordEgressTurn({
            store,
            sessionId: SNever,
            prev: [],
            conversation: [{ id: "h_aaaaaaaaaaaaaaaa_1", role: "user", contentType: "text", text: "a1" }],
            systemText: undefined,
            blockLedger: { state: stateWithBinding, blockContents: new Map() },
            baseSeq: 0,
            nowMs: 5_000,
        });
        const neverMax = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(SNever) as { mx: number }).mx;
        assert.equal(neverMax, 1, "zero-block session with no prior block rows must record append-only K row");
        const neverOverlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, SNever, neverMax),
            egressStateView(H.db, SNever),
        );
        assert.deepEqual(neverOverlay["remintBindings"], { h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1" });

        // P2-2: serializeKstateResidualFromKstateJson prunes dead targets identically to serializeKstateResidual.
        const kstateRaw = JSON.stringify({
            remintBindings: {
                h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1",
                h_deaddeaddeaddead: "h_deaddeaddeaddead_1",
            },
        });
        const fromJson = JSON.parse(
            serializeKstateResidualFromKstateJson(kstateRaw, ["h_aaaaaaaaaaaaaaaa_1"]),
        ) as { remintBindings?: Record<string, string> };
        assert.deepEqual(fromJson.remintBindings, {
            h_aaaaaaaaaaaaaaaa: "h_aaaaaaaaaaaaaaaa_1",
        }, "P2-2: rollback/ingest serializer must prune dead remintBindings targets identically to live serializer");

        // Lossless schema migration check: legacy CHECK (row_type IN ('I','U','D')) upgrades without losing rows.
        const { db: legacyDb } = openSqliteDatabase(":memory:");
        try {
            legacyDb.exec(`CREATE TABLE egress_block_flow (
                session_id TEXT NOT NULL, op_seq INTEGER NOT NULL, flow_op_seq INTEGER NOT NULL DEFAULT 0,
                row_type TEXT NOT NULL CHECK (row_type IN ('I','U','D')),
                block_id TEXT, payload TEXT NOT NULL, kstate_json TEXT, created_at INTEGER NOT NULL,
                PRIMARY KEY (session_id, op_seq)
            ); CREATE TABLE egress_block_state (
                session_id TEXT NOT NULL, block_id TEXT NOT NULL, pos INTEGER NOT NULL, op_seq INTEGER NOT NULL,
                flow_op_seq INTEGER NOT NULL DEFAULT 0, payload TEXT NOT NULL, created_at INTEGER NOT NULL,
                PRIMARY KEY (session_id, block_id)
            );`);
            legacyDb.prepare("INSERT INTO egress_block_flow VALUES ('s-mig', 1, 1, 'I', 'b1', ?, ?, 1000)").run(JSON.stringify(snap()), kstateTurn1);
            migrateSchema(legacyDb);
            assert.equal((legacyDb.prepare("SELECT COUNT(*) AS c FROM egress_block_flow WHERE session_id = 's-mig'").get() as { c: number }).c, 1, "migration must preserve existing block_flow rows");
            egressBlockAppend(legacyDb, "s-mig", [{ type: "K" }], kstateTurn2, 2_000);
            assert.equal(egressBlockReplay(legacyDb, "s-mig", 2).kstate, kstateTurn2);
        } finally {
            legacyDb.close();
        }
    } finally { close(H); }
});

test("R5 P0-A: FULL(394) -> SHORT(2-msg) -> SQLite reload -> FULL preserves all 394 dormant bindings while rejecting unattested dead bindings", () => {
    const H = open();
    try {
        const S = "sess-r5-p0a-394-short-reload";
        const store: EgressOpLogStore = {
            egressStateView: (sid) => egressStateView(H.db, sid),
            egressStateViewAt: (sid, x) => egressStateAt(H.db, sid, x),
            egressStateMaxSeq: (sid) => egressRowHighWater(H.db, sid),
            egressStateMaxRid: (sid) => egressMessageHighWater(H.db, sid),
            egressAppendTurn: (sid, ops, baseSeq, nowMs) => egressAppendTurn(H.db, sid, ops, nowMs, { baseSeq }),
            egressAppendFold: (sid, ops, baseSeq, nowMs, block) => egressAppendFoldTurn(H.db, sid, ops, nowMs, { baseSeq }, block),
            egressFlowWalkBack: () => null,
            egressStateTruncateAfter: () => 0,
            egressBlockView: (sid) => egressBlockView(H.db, sid),
            egressBlockLastKstate: (sid) => egressBlockLastKstate(H.db, sid),
            egressBlockAppendOps: (sid, ops, kstateJson, nowMs) => egressBlockAppend(H.db, sid, ops, kstateJson, nowMs),
        };
        const N = 394;
        const baseIds = Array.from({ length: N }, (_, i) => `h_${i.toString(16).padStart(16, "0")}`);
        const stateFull = createInitialState();
        stateFull.blocks.push({
            blockId: "b1",
            tier: 1,
            summary: "folded history",
            directMessageIds: [...baseIds],
            directBlockIds: [],
            effectiveMessageIds: [...baseIds],
            compressedTokens: 10_000,
            createdAt: 1_000,
            runId: "r1",
            active: true,
            survivedCount: 0,
            generation: "young",
        });
        stateFull.remintBindings = {};
        stateFull.remintProvenance = {};
        for (let i = 0; i < N; i++) {
            const raw = baseIds[i]!;
            const target = `${raw}_1`;
            const ref = `m${String(i + 500).padStart(5, "0")}`;
            stateFull.remintBindings[raw] = target;
            stateFull.remintProvenance[raw] = `v:${target}`;
            stateFull.messageRefs.byRaw[target] = ref;
            stateFull.messageRefs.byRef[ref] = target;
        }
        const blockContents = new Map([["b1", { one: null, full: { text: "folded history", count: N } }]]);

        // 1. FULL turn writes all 394 reminted messages + block b1 + verified provenance into SQLite.
        recordEgressTurn({
            store,
            sessionId: S,
            prev: [],
            conversation: baseIds.map((id, i) => ({
                id: `${id}_1`,
                role: i % 2 === 0 ? "user" as const : "assistant" as const,
                contentType: "text" as const,
                text: `msg-${i}`,
            })),
            systemText: undefined,
            blockLedger: { state: stateFull, blockContents },
            baseSeq: 0,
            nowMs: 1_000,
        });

        // 2. SHORT 2-message turn replaces egress_state live view with ONLY 2 short messages;
        //    stateFull still carries all 394 dormant bindings + provenance.
        const wmFull = egressRowHighWater(H.db, S);
        recordEgressTurn({
            store,
            sessionId: S,
            prev: egressStateView(H.db, S),
            conversation: [
                { id: "h_ffffffffffffff01", role: "user", contentType: "text", text: "short prompt" },
                { id: "h_ffffffffffffff02", role: "assistant", contentType: "text", text: "short reply" },
            ],
            systemText: undefined,
            blockLedger: { state: stateFull, blockContents },
            baseSeq: wmFull,
            nowMs: 2_000,
        });

        // 3. Cold SQLite reload right after SHORT: overlay MUST preserve all 394 dormant bindings!
        const maxBlockSeq = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
        const viewAfterShort = egressStateView(H.db, S);
        assert.equal(viewAfterShort.length, 2, "egress_state holds only the 2 short-turn rows");
        const overlay = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, S, maxBlockSeq),
            viewAfterShort,
        );
        const restoredBindings = overlay["remintBindings"] as Record<string, string> | undefined;
        const restoredProv = overlay["remintProvenance"] as Record<string, string> | undefined;
        assert.equal(Object.keys(restoredBindings ?? {}).length, N, "all 394 dormant bindings must survive SHORT -> SQLite reload");
        assert.equal(Object.keys(restoredProv ?? {}).length, N, "all 394 provenance entries must survive SHORT -> SQLite reload");

        // 3b. Run real kernel processTurn on the cold-reloaded state (with lastPassIds === undefined):
        //     first with a 2nd SHORT turn -> re-persist -> reload -> FULL replay -> ALL 394 survive on wire!
        const core = createCore();
        const cfg = defaultConfig(200_000);
        const coldState = Object.assign(createInitialState(), overlay);
        const shortTurn2 = core.processTurn({
            messages: [
                { id: "h_ffffffffffffff03", role: "user", contentType: "text", text: "short prompt 2" },
                { id: "h_ffffffffffffff04", role: "assistant", contentType: "text", text: "short reply 2" },
            ],
            state: coldState,
            config: cfg,
            tokenCount: 100,
        });
        assert.equal(Object.keys(shortTurn2.state.remintBindings ?? {}).length, N, "back-to-back short turn after reload must retain all 394 dormant bindings");
        const wmShort1 = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS m FROM egress_flow WHERE session_id = ?").get(S) as { m: number }).m;
        recordEgressTurn({
            store,
            sessionId: S,
            prev: egressStateView(H.db, S),
            conversation: shortTurn2.messages,
            systemText: undefined,
            blockLedger: { state: shortTurn2.state, blockContents },
            baseSeq: wmShort1,
            nowMs: 2_500,
        });
        const maxBlockSeq2 = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
        const overlay2 = rebuildEgressKstateOverlay(
            egressBlockReplay(H.db, S, maxBlockSeq2),
            egressStateView(H.db, S),
        );
        const coldState2 = Object.assign(createInitialState(), overlay2);
        const fullReplay = core.processTurn({
            messages: baseIds.map((id, i) => ({
                id,
                role: i % 2 === 0 ? "user" as const : "assistant" as const,
                contentType: "text" as const,
                text: `msg-${i}`,
            })),
            state: coldState2,
            config: cfg,
            tokenCount: 20_000,
        });
        const visibleIds = new Set(fullReplay.messages.map((m) => m.id));
        const survivingCount = baseIds.filter((id) => visibleIds.has(`${id}_1`)).length;
        assert.equal(survivingCount, N, "all 394 reminted messages must be visible on FULL replay after SHORT -> reload -> SHORT -> reload");

        // 4. Negative control: unattested dead binding (no provenance, target absent from view) must NOT be resurrected!
        const replayWithUnattested = {
            blocks: egressBlockReplay(H.db, S, maxBlockSeq).blocks,
            kstate: JSON.stringify({
                remintBindings: { [baseIds[0]!]: `${baseIds[0]!}_1` },
            }),
        };
        const unattestedOverlay = rebuildEgressKstateOverlay(replayWithUnattested, viewAfterShort);
        assert.equal(
            unattestedOverlay["remintBindings"],
            undefined,
            "absent binding without attested provenance must NOT be resurrected on cold reload",
        );

        // 5. P2-2 negative control: cross-root / malformed secondary multi-binding target (`A -> [A_1, B]`)
        // MUST be rejected by overlay sanitization even when A's source block is live and `v:A_1` is attested!
        const replayWithCrossRoot = {
            blocks: egressBlockReplay(H.db, S, maxBlockSeq).blocks,
            kstate: JSON.stringify({
                remintBindings: { [baseIds[0]!]: `${baseIds[0]!}_1` },
                remintProvenance: { [baseIds[0]!]: `v:${baseIds[0]!}_1` },
                remintMultiBindings: { [baseIds[0]!]: [`${baseIds[0]!}_1`, baseIds[1]!] },
            }),
        };
        const crossRootOverlay = rebuildEgressKstateOverlay(replayWithCrossRoot, viewAfterShort);
        assert.equal(
            crossRootOverlay["remintMultiBindings"],
            undefined,
            "P2-2: cross-root secondary target B in remintMultiBindings[A] must be rejected",
        );
    } finally { close(H); }
});

test("R5 P1-D & P2-A: steady-state zero-block ingestSession emits K on every residual change, and dual-clock point-fork / expectedBlockOpSeq enforce exact K precision", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "egress-p1d-"));
    try {
        const dbPath = path.join(dir, "index.db");
        const store = UnifiedStore.open(dbPath);
        const { db } = openSqliteDatabase(dbPath);
        try {
            const sid = "sess-r5-p1d-ingest";
            const rawA = "h_aaaaaaaaaaaaaaaa";
            const targetA1 = "h_aaaaaaaaaaaaaaaa_1";
            // Seed live egress view with targetA1 so overlay validates targetA1 cleanly.
            store.egressAppendTurn(
                sid,
                [{ type: "I", rid: 1, after: null, msgid: "", tokens: 5, typeTag: "text", role: "user", bytes: JSON.stringify({ id: targetA1, role: "user", contentType: "text", text: "a1" }) }],
                0,
                1_000,
            );
            const runIngest = (step: number, withBinding: boolean): void => {
                const state = createInitialState();
                state.messageRefs.byRaw[targetA1] = "m00001";
                state.messageRefs.byRef["m00001"] = targetA1;
                if (withBinding) {
                    state.remintBindings = { [rawA]: targetA1 };
                    state.remintProvenance = { [rawA]: `v:${targetA1}` };
                }
                const legacy: LegacySessionLike = {
                    id: sid,
                    createdAt: 1_000,
                    lastSeen: 1_000 + step * 100,
                    meta: { label: sid, protocol: "google", upstreamOrigin: "https://cloudcode-pa.googleapis.com" },
                    stats: { requests: step },
                    metadata: { egressAuthority: true },
                    state: state as never,
                    blockContents: new Map(),
                    lastMessages: [{ id: targetA1, role: "user", contentType: "text", text: "a1" }],
                    lastMessagesFolded: false,
                };
                const plan = planIngest(legacy);
                const wrote = store.ingestSession(plan);
                assert.equal(wrote, true, `ingest #${step} must succeed`);
            };
            const inspectRestored = () => {
                const lastK = store.egressBlockLastKstate(sid);
                const maxSeq = (db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(sid) as { mx: number }).mx;
                const overlay = rebuildEgressKstateOverlay(
                    egressBlockReplay(db, sid, maxSeq),
                    store.egressStateView(sid),
                );
                return { maxSeq, lastK, bindings: overlay["remintBindings"] };
            };

            // 4 consecutive steady-state (blocks=[]) ingests alternating set/clear/set/clear:
            runIngest(1, true);
            const r1 = inspectRestored();
            assert.equal(r1.maxSeq, 1);
            assert.deepEqual(r1.bindings, { [rawA]: targetA1 });

            runIngest(2, false);
            const r2 = inspectRestored();
            assert.equal(r2.maxSeq, 2, "ingest #2 (steady-state 0-block clear) must append K at op_seq=2");
            assert.equal(r2.bindings, undefined, "ingest #2 clear must restore undefined");

            runIngest(3, true);
            const r3 = inspectRestored();
            assert.equal(r3.maxSeq, 3, "ingest #3 (steady-state 0-block set) must append K at op_seq=3");
            assert.deepEqual(r3.bindings, { [rawA]: targetA1 });

            runIngest(4, false);
            const r4 = inspectRestored();
            assert.equal(r4.maxSeq, 4, "ingest #4 (steady-state 0-block clear) must append K at op_seq=4");
            assert.equal(r4.bindings, undefined, "ingest #4 clear must restore undefined");

            // P2-A: exact dual-clock point-fork under SAME flow_op_seq=1 across K op_seq 1/2/3/4!
            for (const [kSeq, expected] of [[1, { [rawA]: targetA1 }], [2, undefined], [3, { [rawA]: targetA1 }], [4, undefined]] as const) {
                const childId = `child-k-${kSeq}`;
                egressPointFork(db, sid, childId, 1, { maxBlockOpSeq: kSeq });
                const cMax = (db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(childId) as { mx: number }).mx;
                assert.equal(cMax, kSeq, `dual-clock fork at maxBlockOpSeq=${kSeq} must copy exactly ${kSeq} block rows`);
                const cOverlay = rebuildEgressKstateOverlay(
                    egressBlockReplay(db, childId, cMax),
                    egressStateView(db, childId),
                );
                assert.deepEqual(cOverlay["remintBindings"], expected, `dual-clock fork at maxBlockOpSeq=${kSeq} must reproduce exact residual`);
            }

            // P2-A + R6 P2-1: expectedBlockOpSeq rejects concurrent K race under unchanged message watermark
            // with EgressConcurrentWriteError (not EgressBlockCorruptError) so normal fold paths roll back cleanly.
            assert.throws(() => {
                egressAppendFoldTurn(db, sid, [], 9_000, { baseSeq: 1 }, {
                    ops: [{ type: "K" }],
                    kstateJson: "{}",
                    expectedBlockOpSeq: 2, // stale: block log is already at 4!
                });
            }, EgressConcurrentWriteError);
        } finally {
            db.close();
            store.close();
        }
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("R6-08 (P2-1): normal recordEgressTurn enforces dual-clock baseBlockSeq guard and store.egressPointForkSession honors maxBlockOpSeq", () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "bili-r6-08-"));
    try {
        const dbPath = path.join(dir, "index.db");
        const store = UnifiedStore.open(dbPath);
        try {
            const sid = "sess-r6-08";
            const rawA = "h_a608000000000001";
            const rawB = "h_a608000000000002";
            const targetA1 = `${rawA}_1`;

            // Turn 1: record one message + initial remintBinding via normal recordEgressTurn.
            const state1 = createInitialState();
            state1.messageRefs.byRaw[targetA1] = "m00001";
            state1.messageRefs.byRef["m00001"] = targetA1;
            state1.remintBindings = { [rawA]: targetA1 };
            state1.remintProvenance = { [rawA]: `v:${targetA1}` };
            const conv1 = [{ id: targetA1, role: "user" as const, contentType: "text" as const, text: "hello r6-08" }];
            const view1 = recordEgressTurn({
                store,
                sessionId: sid,
                prev: undefined,
                baseSeq: 0,
                baseBlockSeq: 0,
                conversation: conv1,
                systemText: undefined,
                nowMs: 1_000,
                blockLedger: { state: state1, blockContents: new Map() },
            });
            const flowWm = store.egressStateMaxSeq(sid);
            const blockSeq1 = store.egressBlockMaxSeq(sid);
            assert.equal(flowWm, 1);
            assert.equal(blockSeq1, 1);
            // #8856: recordEgressTurn stamps the citation tag into recorded bytes on insert.
            // Subsequent idless echoes carry the stamped row (matching resolveEgressAuthority).
            const conv1Echo = [JSON.parse(view1[0]!.bytes) as { id: string; role: "user"; contentType: "text"; text: string }];

            // Turn 2: concurrent K writer clears remintBindings under the SAME flow_op_seq=1 (advancing block clock to 2).
            const state2 = createInitialState();
            state2.messageRefs.byRaw[targetA1] = "m00001";
            state2.messageRefs.byRef["m00001"] = targetA1;
            recordEgressTurn({
                store,
                sessionId: sid,
                prev: view1,
                baseSeq: flowWm,
                baseBlockSeq: blockSeq1,
                conversation: conv1Echo,
                systemText: undefined,
                nowMs: 2_000,
                blockLedger: { state: state2, blockContents: new Map() },
            });
            assert.equal(store.egressStateMaxSeq(sid), 1, "residual-only K write keeps flow watermark at 1");
            assert.equal(store.egressBlockMaxSeq(sid), 2, "residual-only K write advances block clock to 2");

            // Concurrent stale writer arrives with unchanged flow baseSeq=1 AND stale baseBlockSeq=1
            // while also trying to append message rawB + restore remintBindings: MUST throw
            // EgressConcurrentWriteError and atomically roll back BOTH message & block planes!
            assert.throws(() => {
                recordEgressTurn({
                    store,
                    sessionId: sid,
                    prev: view1,
                    baseSeq: flowWm,
                    baseBlockSeq: blockSeq1, // stale: block log is already at 2!
                    conversation: [
                        ...conv1Echo,
                        { id: rawB, role: "assistant" as const, contentType: "text" as const, text: "must roll back" },
                    ],
                    systemText: undefined,
                    nowMs: 3_000,
                    blockLedger: { state: state1, blockContents: new Map() },
                });
            }, EgressConcurrentWriteError);

            // Atomicity check: neither the message row (rawB) nor a 3rd block row landed!
            assert.equal(store.egressStateMaxSeq(sid), 1, "message plane must roll back on block-clock concurrent write");
            assert.equal(store.egressBlockMaxSeq(sid), 2, "block plane must remain at op_seq=2 without clobbering");
            assert.equal(store.egressStateView(sid).length, 1, "only original message must exist after rollback");

            // Write a 3rd K row restoring remintBindings (still flow_op_seq=1, block op_seq=3).
            recordEgressTurn({
                store,
                sessionId: sid,
                prev: view1,
                baseSeq: flowWm,
                baseBlockSeq: 2,
                conversation: conv1Echo,
                systemText: undefined,
                nowMs: 4_000,
                blockLedger: { state: state1, blockContents: new Map() },
            });
            assert.equal(store.egressBlockMaxSeq(sid), 3);

            // Normal store.egressPointForkSession with explicit { maxBlockOpSeq } reproduces exact K states 1, 2, 3!
            for (const [kSeq, expected] of [
                [1, { [rawA]: targetA1 }],
                [2, undefined],
                [3, { [rawA]: targetA1 }],
            ] as const) {
                const childId = `child-r6-08-${kSeq}`;
                const ok = store.egressPointForkSession(sid, childId, flowWm, { maxBlockOpSeq: kSeq });
                assert.equal(ok, true, `egressPointForkSession(maxBlockOpSeq=${kSeq}) must succeed`);
                assert.equal(store.egressBlockMaxSeq(childId), kSeq);
                const overlay = rebuildEgressKstateOverlay(
                    store.egressBlockReplay(childId, kSeq),
                    store.egressStateView(childId),
                );
                assert.deepEqual(
                    overlay["remintBindings"],
                    expected,
                    `egressPointForkSession(maxBlockOpSeq=${kSeq}) must reproduce exact residual`,
                );
            }
        } finally {
            store.close();
        }
    } finally {
        fs.rmSync(dir, { recursive: true, force: true });
    }
});

test("R6-01 (P0-1): legacy DB without remintProvenance preserves 394 dormant 'a:' bindings across SHORT -> reload -> SHORT -> FULL (warm) and SHORT -> reload -> SHORT -> reload -> FULL", () => {
    for (const extraReloadBeforeFull of [false, true]) {
        const H = open();
        try {
            const S = `sess-r6-01-${extraReloadBeforeFull ? "cold2" : "warm2"}`;
            const N = 394;
            const openingId = "h_0000000000000001";
            const baseIds = Array.from({ length: N }, (_, i) => `h_${(i + 1000).toString(16).padStart(16, "0")}`);
            const dupIds = baseIds.map((b) => `${b}_1`);
            const doneId = "h_000000000000dddd";
            const beforeId = "h_000000000000eeee";
            const shortDiffId = "h_000000000000ff01";
            const shortEndId = "h_000000000000ff02";

            const makeMsg = (id: string, idx: number): CoreMessage => ({
                id,
                role: idx % 2 === 0 ? "user" : "assistant",
                contentType: "text",
                text: `msg-${id}`,
            });

            // 1. Seed legacy DB (NO remintProvenance in kstate_json!) with 394 live _1 targets.
            const legacyBindings: Record<string, string> = {};
            for (let i = 0; i < N; i++) legacyBindings[baseIds[i]!] = dupIds[i]!;
            const initOps = [
                { type: "I" as const, rid: 1, after: null, msgid: "", tokens: 5, typeTag: "text", role: "user", bytes: JSON.stringify(makeMsg(openingId, 0)) },
                ...dupIds.map((id, i) => ({
                    type: "I" as const,
                    rid: i + 2,
                    after: i === 0 ? 1 : i + 1,
                    msgid: "",
                    tokens: 5,
                    typeTag: "text",
                    role: i % 2 === 0 ? "assistant" : "user",
                    bytes: JSON.stringify(makeMsg(id, i + 1)),
                })),
                { type: "I" as const, rid: N + 2, after: N + 1, msgid: "", tokens: 5, typeTag: "text", role: "assistant", bytes: JSON.stringify(makeMsg(doneId, 1)) },
                { type: "I" as const, rid: N + 3, after: N + 2, msgid: "", tokens: 5, typeTag: "text", role: "user", bytes: JSON.stringify(makeMsg(beforeId, 0)) },
            ];
            egressAppendTurn(H.db, S, initOps, 1_000, { baseSeq: 0 });
            const b1: CompressionBlock = {
                blockId: "b1",
                tier: 1,
                summary: "folded b1",
                directMessageIds: [...baseIds],
                directBlockIds: [],
                effectiveMessageIds: [...baseIds],
                compressedTokens: 8_000,
                createdAt: 1_000,
                runId: "r1",
                active: false,
                survivedCount: 0,
                generation: "young",
            };
            egressBlockAppend(
                H.db,
                S,
                [{ type: "I", blockId: "b1", snapshot: snap({ block: b1, active: false, directMessageIds: baseIds, effectiveMessageIds: baseIds }) }],
                JSON.stringify({ remintBindings: legacyBindings }), // legacy pre-provenance sidecar!
                1_000,
            );

            const coldLoad = (): CompressionState => {
                const view = egressStateView(H.db, S);
                const maxB = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
                const overlay = rebuildEgressKstateOverlay(egressBlockReplay(H.db, S, maxB), view);
                const st = createInitialState();
                Object.assign(st, overlay);
                return st;
            };

            const persistEgress = (st: CompressionState, outMsgs: CoreMessage[], nowMs: number): void => {
                const curView = egressStateView(H.db, S);
                const curSeq = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
                const curMaxRid = (H.db.prepare("SELECT COALESCE(MAX(rid), 0) AS mx FROM egress_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
                const dOps = curView.length > 0
                    ? [{ type: "D" as const, start: curView[0]!.rid!, end: curView[curView.length - 1]!.rid! }]
                    : [];
                let rid = curMaxRid;
                const iOps = outMsgs.map((m, idx) => {
                    rid++;
                    return {
                        type: "I" as const,
                        rid,
                        after: idx === 0 ? null : rid - 1,
                        msgid: "",
                        tokens: 5,
                        typeTag: "text",
                        role: m.role,
                        bytes: JSON.stringify(m),
                    };
                });
                egressAppendFoldTurn(
                    H.db,
                    S,
                    [...dOps, ...iOps],
                    nowMs,
                    { baseSeq: curSeq },
                    { ops: [{ type: "K" }], kstateJson: serializeKstateResidual(st) },
                );
            };

            const shortTurn: CoreMessage[] = [
                makeMsg(openingId, 0),
                makeMsg(shortDiffId, 1),
                makeMsg(shortEndId, 0),
            ];
            const fullTurn: CoreMessage[] = [
                makeMsg(openingId, 0),
                ...baseIds.map((b, i) => makeMsg(b, i + 1)),
                makeMsg(doneId, 1),
                makeMsg(beforeId, 0),
            ];
            const core = createCore();
            const cfg = defaultConfig(200_000);
            const runTurn = (msgs: CoreMessage[], st: CompressionState) =>
                core.processTurn({ messages: msgs, state: st, config: cfg, tokenCount: 10_000 });

            // Step 1: initial cold reload of legacy DB -> 394 bindings, no provenance yet.
            let state = coldLoad();
            assert.equal(Object.keys(state.remintBindings ?? {}).length, N);

            // Step 2: First SHORT -> preserves 394 bindings as dormant `a:`, persists K.
            const tShort1 = runTurn(shortTurn, state);
            state = tShort1.state;
            assert.equal(Object.keys(state.remintBindings ?? {}).length, N);
            assert.equal(state.remintProvenance?.[baseIds[0]!], `a:${dupIds[0]!}`);
            persistEgress(state, tShort1.messages, 2_000);

            // Step 3: SQLite cold reload -> 394 dormant `a:` bindings restored (`br === null`!).
            state = coldLoad();
            assert.equal(Object.keys(state.remintBindings ?? {}).length, N);
            assert.equal(state.messageRefs.byRaw[dupIds[0]!], undefined, "dormant target has no live ref after SHORT reload");

            // Step 4: Second SHORT -> establishes `lastPassIds` (warm!) while targets remain dormant (`br === null`).
            const tShort2 = runTurn(shortTurn, state);
            state = tShort2.state;
            assert.equal(Object.keys(state.remintBindings ?? {}).length, N);
            persistEgress(state, tShort2.messages, 3_000);

            if (extraReloadBeforeFull) {
                state = coldLoad();
            }

            // Step 5: FULL replay -> ALL 394 bindings & visible `_1` messages MUST survive!
            const tFull1 = runTurn(fullTurn, state);
            state = tFull1.state;
            assert.equal(Object.keys(state.remintBindings ?? {}).length, N, "all 394 legacy dormant bindings must survive FULL");
            const visibleDups1 = tFull1.messages.filter((m) => m.id.endsWith("_1"));
            assert.equal(visibleDups1.length, N, "all 394 _1 messages must remain visible on wire");
            assert.equal(state.blocks.find((b) => b.blockId === "b1")?.active, false);

            // Step 6: Second consecutive FULL replay -> still all 394 preserved!
            const tFull2 = runTurn(fullTurn, state);
            assert.equal(Object.keys(tFull2.state.remintBindings ?? {}).length, N, "second FULL must keep all 394 bindings");
            assert.equal(tFull2.messages.filter((m) => m.id.endsWith("_1")).length, N);
        } finally { close(H); }
    }
});

test("R6-02 (P1-1A): legacy polluted 394 bindings across 5 blocks self-heal after SQLite cold reload instead of upgrading to 'v:'", () => {
    const H = open();
    try {
        const S = "sess-r6-02-polluted";
        const N = 394;
        const blockSizes = [80, 80, 80, 80, 74];
        const openingId = "h_0000000000000001";
        const baseIds = Array.from({ length: N }, (_, i) => `h_${(i + 2000).toString(16).padStart(16, "0")}`);
        const pollutedIds = baseIds.map((b) => `${b}_1`);
        const tailIds = Array.from({ length: 4 }, (_, i) => `h_${(i + 9000).toString(16).padStart(16, "0")}`);

        const makeMsg = (id: string, idx: number): CoreMessage => ({
            id,
            role: idx % 2 === 0 ? "user" : "assistant",
            contentType: "text",
            text: `msg-${id}`,
        });

        // Build legacy polluted SQLite view:
        // - opening at rid 1 (m00001)
        // - 4 tail messages originally issued at rid 396..399 (m00396..m00399)
        // - 394 polluted _1 messages double-minted later at rid 436..829 (m00436..m00829)
        const initOps = [
            { type: "I" as const, rid: 1, after: null, msgid: "", tokens: 5, typeTag: "text", role: "user", bytes: JSON.stringify(makeMsg(openingId, 0)) },
            ...pollutedIds.map((id, i) => ({
                type: "I" as const,
                rid: 436 + i,
                after: i === 0 ? 1 : 436 + i - 1,
                msgid: "",
                tokens: 5,
                typeTag: "text",
                role: i % 2 === 0 ? "assistant" : "user",
                bytes: JSON.stringify(makeMsg(id, i + 1)),
            })),
            ...tailIds.map((id, i) => ({
                type: "I" as const,
                rid: 396 + i,
                after: i === 0 ? 436 + N - 1 : 396 + i - 1,
                msgid: "",
                tokens: 5,
                typeTag: "text",
                role: i % 2 === 0 ? "user" : "assistant",
                bytes: JSON.stringify(makeMsg(id, i)),
            })),
        ];
        egressAppendTurn(H.db, S, initOps, 1_000, { baseSeq: 0 });

        const pollutedBindings: Record<string, string> = {};
        for (let i = 0; i < N; i++) pollutedBindings[baseIds[i]!] = pollutedIds[i]!;
        let offset = 0;
        const blockOps = blockSizes.map((sz, idx) => {
            const slice = baseIds.slice(offset, offset + sz);
            const blockId = `b${idx + 1}`;
            const blk: CompressionBlock = {
                blockId,
                tier: 1,
                summary: `summary-${blockId}`,
                directMessageIds: [...slice],
                directBlockIds: [],
                effectiveMessageIds: [...slice],
                compressedTokens: sz * 20,
                createdAt: 1_000,
                runId: "r1",
                active: false,
                survivedCount: 0,
                generation: "young",
            };
            offset += sz;
            return {
                type: "I" as const,
                blockId,
                snapshot: snap({ block: blk, active: false, directMessageIds: slice, effectiveMessageIds: slice }),
            };
        });
        egressBlockAppend(H.db, S, blockOps, JSON.stringify({ remintBindings: pollutedBindings }), 1_000);

        // Cold reload from SQLite (lastPassIds is undefined, no provenance!)
        const view = egressStateView(H.db, S);
        const maxB = (H.db.prepare("SELECT COALESCE(MAX(op_seq), 0) AS mx FROM egress_block_flow WHERE session_id = ?").get(S) as { mx: number }).mx;
        const overlay = rebuildEgressKstateOverlay(egressBlockReplay(H.db, S, maxB), view);
        let state = createInitialState();
        Object.assign(state, overlay);
        assert.equal(Object.keys(state.remintBindings ?? {}).length, N);

        const fullInput: CoreMessage[] = [
            makeMsg(openingId, 0),
            ...baseIds.map((b, i) => makeMsg(b, i + 1)),
            ...tailIds.map((t, i) => makeMsg(t, i)),
        ];
        const core = createCore();
        const cfg = defaultConfig(200_000);

        // Turn 1 (cold, !hasPriorPass): conservative retention, MUST NOT upgrade to `v:`!
        const t1 = core.processTurn({ messages: fullInput, state, config: cfg, tokenCount: 50_000 });
        state = t1.state;
        for (const b of baseIds.slice(0, 5)) {
            assert.notEqual(
                state.remintProvenance?.[b],
                `v:${b}_1`,
                "unverified legacy polluted binding MUST NOT be upgraded to verified 'v:' on replay",
            );
        }

        // Turns 2, 3, 4: positive double-mint timeline proof revokes all 394 polluted
        // bindings and reactivates all 5 historical blocks!
        for (const turn of [2, 3, 4]) {
            const res = core.processTurn({ messages: fullInput, state, config: cfg, tokenCount: 50_000 });
            state = res.state;
            assert.equal(Object.keys(state.remintBindings ?? {}).length, 0, `Turn ${turn}: polluted bindings must be cleared`);
            assert.equal(state.blocks.filter((b) => b.active).length, 5, `Turn ${turn}: all 5 historical blocks must reactivate`);
            assert.equal(res.messages.length, 10, `Turn ${turn}: opening + 5 summaries + 4 tail = 10 outbound messages`);
        }
    } finally { close(H); }
});
