import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createCore } from "../src/compress.js";
import { createInitialState } from "../src/state.js";
import { defaultConfig } from "../src/config.js";
import { prune } from "../src/prune.js";
import { applyRemintBindings, remintCoveredLiveIdsWithBindings } from "../src/instance-reid.js";
import { collectBlockContent } from "../src/decompress.js";
import { buildStatusReport } from "../src/report.js";
import { coreToGoogle, googleToCore, type GoogleRequestBody } from "../src/wire/google.js";
import type { BiliMessage } from "../src/wire/bili-message.js";
import type { CompressionBlock, CoreMessage } from "../src/types.js";

const USER0 = "h_0000000000000001";
const HASH_A = "h_d0d3b9bd9b9befe2";
const HASH_B = "h_bbbbbbbbbbbbbbbb";
const HASH_C = "h_cccccccccccccccc";
const HASH_R1 = "h_1111111111111111";
const HASH_R2 = "h_2222222222222222";

function user(id: string, text = "u"): BiliMessage {
  return { id, role: "user", contentType: "text", text };
}

function signedCall(
  id: string,
  callId: string,
  wireIndex: number,
  sig = "SIG-LEAD",
): BiliMessage {
  return {
    id,
    role: "assistant",
    contentType: "tool-call",
    toolName: "read_file",
    toolCallId: callId,
    text: `{"Path":"types/fleet.ts"}`,
    wireIndex,
    googleThoughtSignature: sig,
    rawGoogleParts: [
      {
        functionCall: {
          name: "read_file",
          args: { Path: "types/fleet.ts" },
          id: callId,
        },
        thoughtSignature: sig,
      },
    ],
  };
}

function unsignedCall(
  id: string,
  callId: string,
  wireIndex: number,
): BiliMessage {
  return {
    id,
    role: "assistant",
    contentType: "tool-call",
    toolName: "read_file",
    toolCallId: callId,
    text: `{"Path":"index.css"}`,
    wireIndex,
    rawGoogleParts: [
      {
        functionCall: {
          name: "read_file",
          args: { Path: "index.css" },
          id: callId,
        },
      },
    ],
  };
}

function toolResult(id: string, callId: string, wireIndex: number): BiliMessage {
  return {
    id,
    role: "tool",
    contentType: "tool-result",
    toolName: "read_file",
    toolCallId: callId,
    text: `content-${callId}`,
    wireIndex,
    rawGoogleParts: [
      {
        functionResponse: {
          name: "read_file",
          response: { output: `content-${callId}` },
          id: callId,
        },
      },
    ],
  };
}

function activeBlock(blockId: string, ids: string[]): CompressionBlock {
  return {
    blockId,
    runId: `r_${blockId}`,
    tier: 1,
    summary: `summary-${blockId}`,
    directMessageIds: ids,
    effectiveMessageIds: ids,
    directBlockIds: [],
    compressedTokens: 500,
    createdAt: 1,
    survivedCount: 0,
    generation: "young",
    active: true,
  };
}

describe("issue #8135: remint persistence across turns & prune signed-lead backstop", () => {
  it("keeps reminted signed lead call alive and ref-stable across Turn N, N+1, N+2", () => {
    const core = createCore();
    const state = createInitialState();
    state.messageRefs.byRaw[HASH_A] = "m00021";
    state.messageRefs.byRef["m00021"] = HASH_A;
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.lastPassIds = [USER0];

    const baseWire: BiliMessage[] = [
      user(USER0, "open"),
      signedCall(HASH_A, "c1", 17, "SIG-TURN17"),
      unsignedCall(HASH_B, "c2", 17),
      toolResult(HASH_R1, "c1", 18),
      toolResult(HASH_R2, "c2", 18),
    ];

    // Turn N: HASH_A collides with b1, gets reminted to HASH_A_1.
    const turnN = core.processTurn({
      messages: baseWire,
      state,
      config: defaultConfig(200_000),
      tokenCount: 5000,
    });
    const refN = turnN.state.messageRefs.byRaw[`${HASH_A}_1`];
    assert.ok(refN, "Turn N must allocate a ref for reminted HASH_A_1");
    assert.ok(
      turnN.state.lastPassIds?.includes(`${HASH_A}_1`),
      "Turn N must persist post-remint id into lastPassIds",
    );
    assert.ok(
      !turnN.state.lastPassIds?.includes(HASH_A),
      "Turn N must not pollute lastPassIds with pre-remint bare id",
    );
    assert.equal(turnN.state.remintBindings?.[HASH_A], `${HASH_A}_1`);

    // Turn N+1: client resends same raw ids plus a new user turn (no compress).
    const turnN1 = core.processTurn({
      messages: [...baseWire, user(HASH_C, "next step")],
      state: turnN.state,
      config: defaultConfig(200_000),
      tokenCount: 5500,
    });
    assert.equal(
      turnN1.state.messageRefs.byRaw[`${HASH_A}_1`],
      refN,
      "Turn N+1 must keep the exact same ref (zero ref churn)",
    );
    assert.equal(
      turnN1.state.messageRefs.byRaw[`${HASH_A}_2`],
      undefined,
      "Turn N+1 must not drift to _2",
    );
    const liveCallsN1 = turnN1.messages.filter(
      (m) => m.contentType === "tool-call",
    );
    assert.equal(liveCallsN1.length, 2, "both parallel calls must survive Turn N+1");
    assert.equal(liveCallsN1[0]!.id, `${HASH_A}_1`);
    assert.equal(liveCallsN1[1]!.id, HASH_B);

    const rebuilt = coreToGoogle(turnN1.messages as BiliMessage[]);
    const modelTurn = rebuilt.find((c) => c.role === "model")!;
    assert.equal(modelTurn.parts[0]!.thoughtSignature, "SIG-TURN17");
    assert.equal(modelTurn.parts[1]!.functionCall?.name, "read_file");

    // Turn N+2: still stable.
    const turnN2 = core.processTurn({
      messages: [...baseWire, user(HASH_C, "next step"), user("h_dddddddddddddddd", "more")],
      state: turnN1.state,
      config: defaultConfig(200_000),
      tokenCount: 6000,
    });
    assert.equal(turnN2.state.messageRefs.byRaw[`${HASH_A}_1`], refN);
    assert.equal(turnN2.state.messageRefs.byRaw[`${HASH_A}_2`], undefined);
    assert.equal(
      turnN2.messages.filter((m) => m.contentType === "tool-call").length,
      2,
    );
  });

  it("assigns stable distinct ids when a second identical message arrives later", () => {
    const core = createCore();
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.lastPassIds = [USER0];

    const turn1 = core.processTurn({
      messages: [user(USER0, "open"), user(HASH_A, "repeat")],
      state,
      config: defaultConfig(200_000),
      tokenCount: 1000,
    });
    assert.equal(turn1.state.remintBindings?.[HASH_A], `${HASH_A}_1`);

    // Turn 2: a second identical user message arrives; converter numbers them HASH_A and HASH_A_1.
    const turn2 = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(HASH_A, "repeat"),
        user(`${HASH_A}_1`, "repeat"),
      ],
      state: turn1.state,
      config: defaultConfig(200_000),
      tokenCount: 1200,
    });
    assert.deepEqual(turn2.state.lastPassIds, [
      USER0,
      `${HASH_A}_1`,
      `${HASH_A}_2`,
    ]);

    // Turn 3: exact resend remains a fixed point (no _2 -> _3 drift).
    const turn3 = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(HASH_A, "repeat"),
        user(`${HASH_A}_1`, "repeat"),
      ],
      state: turn2.state,
      config: defaultConfig(200_000),
      tokenCount: 1200,
    });
    assert.deepEqual(turn3.state.lastPassIds, [
      USER0,
      `${HASH_A}_1`,
      `${HASH_A}_2`,
    ]);
  });

  it("keeps a subsequently folded reminted id folded and tail-aligns if host trims it", () => {
    const core = createCore();
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.lastPassIds = [USER0];

    const turn1 = core.processTurn({
      messages: [user(USER0, "open"), user(HASH_A, "repeat")],
      state,
      config: defaultConfig(200_000),
      tokenCount: 1000,
    });
    const turn2 = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(HASH_A, "repeat"),
        user(`${HASH_A}_1`, "repeat"),
      ],
      state: turn1.state,
      config: defaultConfig(200_000),
      tokenCount: 1200,
    });

    // Fold HASH_A_1 into b2 while HASH_A_2 stays live.
    turn2.state.blocks.push(activeBlock("b2", [`${HASH_A}_1`]));

    const turn3 = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(HASH_A, "repeat"),
        user(`${HASH_A}_1`, "repeat"),
      ],
      state: turn2.state,
      config: defaultConfig(200_000),
      tokenCount: 1200,
    });
    assert.ok(
      !turn3.messages.some((m) => m.id === `${HASH_A}_1`),
      "folded HASH_A_1 must stay pruned",
    );
    assert.ok(
      turn3.messages.some((m) => m.id === `${HASH_A}_2`),
      "live HASH_A_2 must survive",
    );

    // Host now trims the older (folded) message so only the surviving second copy arrives as bare HASH_A.
    const turn4 = core.processTurn({
      messages: [user(USER0, "open"), user(HASH_A, "repeat")],
      state: turn3.state,
      config: defaultConfig(200_000),
      tokenCount: 1200,
    });
    assert.ok(
      turn4.messages.some((m) => m.id === `${HASH_A}_2`),
      "tail-aligned surviving copy must keep HASH_A_2 instead of colliding with folded HASH_A_1",
    );
  });

  it("prune backstop protects a signed lead + paired result when an unsigned same-wireIndex sibling survives", () => {
    const state = createInitialState();
    // Simulate a pre-fix polluted block covering only the signed lead (HASH_A) + its result (HASH_R1).
    state.blocks.push(activeBlock("b1", [HASH_A, HASH_R1]));

    const messages: CoreMessage[] = [
      user(USER0, "open"),
      signedCall(HASH_A, "c1", 17, "SIG-BACKSTOP"),
      unsignedCall(HASH_B, "c2", 17),
      toolResult(HASH_R1, "c1", 18),
      toolResult(HASH_R2, "c2", 18),
    ];

    const pruned = prune(messages, state);
    const ids = pruned.map((m) => m.id);
    assert.ok(ids.includes(HASH_A), "signed lead must be kept by backstop");
    assert.ok(ids.includes(HASH_B), "unsigned sibling stays kept");
    assert.ok(ids.includes(HASH_R1), "paired result of kept signed lead must survive");
    assert.ok(ids.includes(HASH_R2), "sibling result stays kept");
  });

  it("prune backstop negative gates: whole-batch folds and reverse (#564) folds still prune normally", () => {
    // 1. Whole parallel batch covered -> must fold completely.
    const stateWhole = createInitialState();
    stateWhole.blocks.push(activeBlock("b1", [HASH_A, HASH_B, HASH_R1, HASH_R2]));
    const messages: CoreMessage[] = [
      user(USER0, "open"),
      signedCall(HASH_A, "c1", 17, "SIG-WHOLE"),
      unsignedCall(HASH_B, "c2", 17),
      toolResult(HASH_R1, "c1", 18),
      toolResult(HASH_R2, "c2", 18),
      user(HASH_C, "after"),
    ];
    const prunedWhole = prune(messages, stateWhole);
    assert.ok(!prunedWhole.some((m) => m.id === HASH_A || m.id === HASH_B));

    // 2. Reverse direction: unsigned sibling covered while signed lead survives -> allowed to prune unsigned sibling.
    const stateReverse = createInitialState();
    stateReverse.blocks.push(activeBlock("b1", [HASH_B, HASH_R2]));
    const prunedReverse = prune(messages, stateReverse);
    assert.ok(prunedReverse.some((m) => m.id === HASH_A));
    assert.ok(!prunedReverse.some((m) => m.id === HASH_B));
  });

  it("cold restart without lastPassIds preserves persisted remintBindings without over-reminting unbound echoes", () => {
    const core = createCore();
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A, HASH_C]));
    state.lastPassIds = [USER0];

    const turnN = core.processTurn({
      messages: [
        user(USER0, "open"),
        signedCall(HASH_A, "c1", 17, "SIG-RESTART"),
        unsignedCall(HASH_B, "c2", 17),
        toolResult(HASH_R1, "c1", 18),
        toolResult(HASH_R2, "c2", 18),
      ],
      state,
      config: defaultConfig(200_000),
      tokenCount: 5000,
    });
    assert.equal(turnN.state.remintBindings?.[HASH_A], `${HASH_A}_1`);

    // Simulate cold restart where lastPassIds was trimmed by storage (undefined)
    // while remintBindings survived in kstate residual.
    const restartedState = { ...turnN.state, lastPassIds: undefined };
    const afterRestart = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(HASH_C, "folded-echo"),
        signedCall(HASH_A, "c1", 17, "SIG-RESTART"),
        unsignedCall(HASH_B, "c2", 17),
        toolResult(HASH_R1, "c1", 18),
        toolResult(HASH_R2, "c2", 18),
      ],
      state: restartedState,
      config: defaultConfig(200_000),
      tokenCount: 5500,
    });
    assert.equal(
      afterRestart.state.remintBindings?.[HASH_A],
      `${HASH_A}_1`,
      "established binding must survive cold restart without lastPassIds",
    );
    assert.ok(
      afterRestart.messages.some((m) => m.id === `${HASH_A}_1`),
      "bound signed lead must survive first post-restart turn",
    );
    assert.ok(
      !afterRestart.messages.some((m) => m.id === `${HASH_C}_1`),
      "unbound folded echo must NOT be reminted when lastPassIds is absent",
    );
  });

  it("prune backstop also protects a covered signed thought/text part when an unsigned same-wireIndex call survives", () => {
    const THOUGHT_ID = "h_eeeeeeeeeeeeeeee";
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [THOUGHT_ID]));

    const signedThought: BiliMessage = {
      id: THOUGHT_ID,
      role: "assistant",
      contentType: "reasoning",
      text: "planning",
      wireIndex: 17,
      googleThoughtSignature: "SIG-THOUGHT",
      rawGoogleParts: [{ thought: true, text: "planning", thoughtSignature: "SIG-THOUGHT" }],
    };
    const messages: CoreMessage[] = [
      user(USER0, "open"),
      signedThought,
      unsignedCall(HASH_B, "c2", 17),
      toolResult(HASH_R2, "c2", 18),
    ];

    const pruned = prune(messages, state);
    assert.ok(
      pruned.some((m) => m.id === THOUGHT_ID),
      "covered signed thought part must be kept when an unsigned same-wireIndex call survives",
    );
    assert.ok(pruned.some((m) => m.id === HASH_B));
  });

  it("whole-block echo guard prevents reminting folded history after a short pass overwrote lastPassIds", () => {
    const core = createCore();
    const state = createInitialState();
    const b1Ids = [
      "h_1000000000000001",
      "h_1000000000000002",
      "h_1000000000000003",
      "h_1000000000000004",
    ];
    state.blocks.push(activeBlock("b1", b1Ids));
    // Every real session that created b1 has already assigned m00001 to its
    // opening message USER0; a short interleaved pass only overwrites lastPassIds.
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    // Simulate a short interleaved request that overwrote lastPassIds with 2 unrelated messages.
    state.lastPassIds = ["h_9999999999999991", "h_9999999999999992"];

    const fullHistory: BiliMessage[] = [
      user(USER0, "open"),
      user(b1Ids[0]!, "old-1"),
      user(b1Ids[1]!, "old-2"),
      user(b1Ids[2]!, "old-3"),
      user(b1Ids[3]!, "old-4"),
      user(HASH_C, "recent"),
    ];
    const out = core.processTurn({
      messages: fullHistory,
      state,
      config: defaultConfig(200_000),
      tokenCount: 4000,
    });
    assert.equal(
      out.state.remintBindings,
      undefined,
      "whole-block replay must NOT be reminted into remintBindings",
    );
    for (const id of b1Ids) {
      assert.ok(
        !out.messages.some((m) => m.id === id || m.id === `${id}_1`),
        `folded echo ${id} must stay pruned by b1 instead of escaping via _1 remint`,
      );
    }

    // Negative gate: a single isolated duplicate from that same 4-message block MUST still remint.
    const isolated = core.processTurn({
      messages: [user(USER0, "open"), user(b1Ids[0]!, "old-1"), user(HASH_C, "recent")],
      state,
      config: defaultConfig(200_000),
      tokenCount: 4000,
    });
    assert.equal(
      isolated.state.remintBindings?.[b1Ids[0]!],
      `${b1Ids[0]!}_1`,
      "single isolated duplicate from a multi-message block must still remint",
    );
  });

  it("applyCompression and statusReport resolve reminted refs against pre-remint host originalMessages (#6057)", () => {
    const core = createCore();
    const state = createInitialState();
    state.messageRefs.byRaw[HASH_A] = "m00001";
    state.messageRefs.byRef["m00001"] = HASH_A;
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.lastPassIds = [USER0];

    const filler = "x".repeat(400);
    const preRemintMessages: BiliMessage[] = [
      user(USER0, "open " + filler),
      user(HASH_A, "repeated-live " + filler),
      user(HASH_B, "middle " + filler),
      user(HASH_C, "tail " + filler),
    ];
    const cfg = {
      ...defaultConfig(200_000),
      preserveRecentMessages: 1,
      preserveRecentTokens: 0,
      compress: {
        ...defaultConfig(200_000).compress,
        minCompressRange: 1,
        minSummaryLength: 1,
      },
    };
    const turn = core.processTurn({
      messages: preRemintMessages,
      state,
      config: cfg,
      tokenCount: 2000,
    });
    const remintedRef = turn.state.messageRefs.byRaw[`${HASH_A}_1`];
    const midRef = turn.state.messageRefs.byRaw[HASH_B];
    assert.ok(remintedRef && midRef, "reminted message and neighbor must have refs");

    // buildStatusReport receives pre-remint host originalMessages (exact relay.ts shape):
    // must NOT flag reminted refs as "refs unresolvable".
    const report = buildStatusReport(
      turn.state,
      turn.messages,
      (t) => Math.ceil(t.length / 4),
      {
        scope: "uncompressed",
        config: cfg,
        originalMessages: preRemintMessages,
      },
    );
    assert.ok(
      !report.includes("refs unresolvable"),
      `statusReport must resolve reminted refs against pre-remint originalMessages:\n${report}`,
    );

    // applyCompression receives pre-remint host originalMessages: must succeed cleanly.
    const applied = core.applyCompression({
      state: turn.state,
      messages: preRemintMessages,
      config: cfg,
      ranges: [
        {
          startRef: remintedRef!,
          endRef: midRef!,
          summary: "compressed reminted span",
        },
      ],
    });
    assert.equal(applied.result.errors.length, 0, JSON.stringify(applied.result.errors));
    assert.equal(applied.result.blocksCreated, 1);

    // Idempotency check on applyRemintBindings (including chained bindings HASH -> HASH_1 -> HASH_2).
    const chainedState = createInitialState();
    chainedState.remintBindings = {
      [HASH_A]: `${HASH_A}_1`,
      [`${HASH_A}_1`]: `${HASH_A}_2`,
    };
    const once = applyRemintBindings(
      [user(HASH_A, "a"), user(`${HASH_A}_1`, "b")],
      chainedState,
    );
    assert.deepEqual(
      once.map((m) => m.id),
      [`${HASH_A}_1`, `${HASH_A}_2`],
    );
    const twice = applyRemintBindings(once, chainedState);
    assert.deepEqual(
      twice.map((m) => m.id),
      [`${HASH_A}_1`, `${HASH_A}_2`],
      "applyRemintBindings must be strictly idempotent on already-reminted arrays",
    );
  });

  it("P0-1: does NOT swallow out-of-order trailing duplicate turns matching 3/6 of an active block", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4, 5, 6].map((n) => `h_000000000000010${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.lastPassIds = ["h_0000000000000201", "h_0000000000000202"];

    const incoming: CoreMessage[] = [
      user("h_0000000000000201", "current"),
      { id: "h_0000000000000202", role: "assistant", contentType: "text", text: "response" },
      user(ids[2]!, "retry"),
      { id: ids[1]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[0]!, "run"),
    ];

    const turn = core.processTurn({
      messages: incoming,
      state,
      config: cfg,
      tokenCount: 500,
    });
    const survivingTexts = turn.messages.map((m) => m.text ?? "");
    assert.ok(
      survivingTexts.some((t) => t.includes("run")),
      `latest user instruction 'run' must NOT be swallowed by b1: ${JSON.stringify(survivingTexts)}`,
    );
    assert.ok(survivingTexts.some((t) => t.includes("retry")), "duplicate 'retry' must survive");
    assert.ok(survivingTexts.some((t) => t.includes("ok")), "duplicate 'ok' must survive");
  });

  it("P0-1: does NOT swallow same-order trailing repeated tool batch appearing after newer ref anchors", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4, 5, 6].map((n) => `h_000000000000030${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    // Historical ref timeline: b1 occupies m00002..m00007; later turns occupy m00020..m00021.
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    for (let i = 0; i < ids.length; i++) {
      const ref = `m${String(i + 2).padStart(5, "0")}`;
      state.messageRefs.byRaw[ids[i]!] = ref;
      state.messageRefs.byRef[ref] = ids[i]!;
    }
    const laterU = "h_0000000000000401";
    const laterA = "h_0000000000000402";
    state.messageRefs.byRaw[laterU] = "m00020";
    state.messageRefs.byRef["m00020"] = laterU;
    state.messageRefs.byRaw[laterA] = "m00021";
    state.messageRefs.byRef["m00021"] = laterA;
    state.lastPassIds = [USER0, laterU, laterA];

    // New turn replays the same 4 tool messages in the SAME order at the tail (after m00021).
    const incoming: CoreMessage[] = [
      user(USER0, "open"),
      user(laterU, "later task"),
      { id: laterA, role: "assistant", contentType: "text", text: "later reply" },
      user(ids[0]!, "read A"),
      { id: ids[1]!, role: "assistant", contentType: "text", text: "res A" },
      user(ids[2]!, "read B"),
      { id: ids[3]!, role: "assistant", contentType: "text", text: "res B" },
    ];

    const turn = core.processTurn({
      messages: incoming,
      state,
      config: cfg,
      tokenCount: 800,
    });
    const outIds = turn.messages.map((m) => m.id);
    for (const id of ids.slice(0, 4)) {
      assert.ok(
        outIds.includes(`${id}_1`),
        `trailing repeated ${id} after newer anchor m00021 must remint and survive (got ${JSON.stringify(outIds)})`,
      );
    }
  });

  it("P1-1: preserves 1-2 message small blocks and truncated large blocks (49/100) when timeline-anchored", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);

    // Small 2-message block anchored between m00001 and m00004.
    const e1 = "h_0000000000000501";
    const e2 = "h_0000000000000502";
    const afterU = "h_0000000000000503";
    const newU = "h_0000000000000504";
    const smallState = createInitialState();
    smallState.blocks.push(activeBlock("b1", [e1, e2]));
    for (const [idx, id] of [USER0, e1, e2, afterU].entries()) {
      const ref = `m${String(idx + 1).padStart(5, "0")}`;
      smallState.messageRefs.byRaw[id] = ref;
      smallState.messageRefs.byRef[ref] = id;
    }
    smallState.lastPassIds = [newU];

    const smallTurn = core.processTurn({
      messages: [
        user(USER0, "open"),
        user(e1, "e1"),
        { id: e2, role: "assistant", contentType: "text", text: "e2" },
        user(afterU, "after"),
        user(newU, "latest"),
      ],
      state: smallState,
      config: cfg,
      tokenCount: 400,
    });
    assert.equal(smallTurn.state.remintBindings, undefined);
    assert.equal(smallTurn.state.blocks[0]!.active, true);
    assert.ok(!smallTurn.messages.some((m) => m.id.startsWith(e1) || m.id.startsWith(e2)));

    // Truncated 100-message block replaying a contiguous 49-message slice before a live tail.
    const bigIds = Array.from({ length: 100 }, (_, i) => `h_000000000001${String(i).padStart(4, "0")}`);
    const bigState = createInitialState();
    bigState.blocks.push(activeBlock("b1", bigIds));
    bigState.messageRefs.byRaw[USER0] = "m00001";
    bigState.messageRefs.byRef["m00001"] = USER0;
    bigState.lastPassIds = [newU];
    const bigTurn = core.processTurn({
      messages: [
        user(USER0, "open"),
        ...bigIds.slice(0, 49).map((id, i) =>
          i % 2 === 0
            ? user(id, `u-${i}`)
            : { id, role: "assistant" as const, contentType: "text" as const, text: `a-${i}` },
        ),
        user(newU, "latest"),
      ],
      state: bigState,
      config: cfg,
      tokenCount: 1000,
    });
    assert.equal(bigTurn.state.remintBindings, undefined);
    assert.equal(bigTurn.state.blocks[0]!.active, true);
    assert.ok(bigTurn.messages.length <= 4, `expected pruned view <= 4 msgs, got ${bigTurn.messages.length}`);
  });

  it("P1-2: self-heals a polluted 410-message / 394-covered / 5-block session with stale remintBindings", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const state = createInitialState();
    const historyIds = Array.from(
      { length: 394 },
      (_, i) => `h_000000000002${String(i).padStart(4, "0")}`,
    );
    const tailIds = Array.from(
      { length: 15 },
      (_, i) => `h_000000000003${String(i).padStart(4, "0")}`,
    );
    const chunkSizes = [80, 80, 80, 80, 74];
    let offset = 0;
    const pollutedBindings: Record<string, string> = {};
    for (let b = 0; b < chunkSizes.length; b++) {
      const slice = historyIds.slice(offset, offset + chunkSizes[b]!);
      offset += chunkSizes[b]!;
      state.blocks.push(activeBlock(`b${b + 1}`, slice));
      for (const id of slice) pollutedBindings[id] = `${id}_1`;
    }
    state.remintBindings = pollutedBindings;
    state.lastPassIds = [USER0, ...historyIds.map((id) => `${id}_1`), ...tailIds];

    const fullInbound: CoreMessage[] = [
      user(USER0, "open"),
      ...historyIds.map((id, i) =>
        i % 2 === 0
          ? user(id, `h-u-${i}`)
          : { id, role: "assistant" as const, contentType: "text" as const, text: `h-a-${i}` },
      ),
      ...tailIds.map((id, i) =>
        i % 2 === 0
          ? user(id, `t-u-${i}`)
          : { id, role: "assistant" as const, contentType: "text" as const, text: `t-a-${i}` },
      ),
    ];

    const turn = core.processTurn({
      messages: fullInbound,
      state,
      config: cfg,
      tokenCount: 50_000,
    });
    assert.equal(turn.state.blocks.filter((b) => b.active).length, 5);
    assert.equal(turn.state.remintBindings, undefined, "all 394 polluted bindings must self-heal");
    assert.ok(
      turn.messages.length <= 25,
      `outbound should shrink back to ~21 msgs (5 summaries + 16 live), got ${turn.messages.length}`,
    );
  });

  it("P1-3: keeps partial arrays idempotent and does NOT shift cloned [A_1, A_2] into [A_2, A_3]", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.remintBindings = {
      [HASH_A]: `${HASH_A}_1`,
      [`${HASH_A}_1`]: `${HASH_A}_2`,
    };
    state.lastPassIds = [USER0, `${HASH_A}_1`, `${HASH_A}_2`];

    // Partial slice [A] -> [A_1] -> [A_1]
    const singleOnce = applyRemintBindings([user(HASH_A, "a")], state);
    assert.deepEqual(singleOnce.map((m) => m.id), [`${HASH_A}_1`]);
    const singleTwice = applyRemintBindings(singleOnce, state);
    assert.deepEqual(singleTwice.map((m) => m.id), [`${HASH_A}_1`]);
    const singleSpread = applyRemintBindings([...singleOnce], state);
    assert.deepEqual(singleSpread.map((m) => m.id), [`${HASH_A}_1`]);

    // Partial mixed [A, A_2] -> [A_1, A_2]
    const mixed = applyRemintBindings(
      [user(HASH_A, "a"), user(`${HASH_A}_2`, "c")],
      state,
    );
    assert.deepEqual(mixed.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`]);

    // Cloned post-remint array [A_1, A_2] re-fed into remintCoveredLiveIdsWithBindings
    const clonedPostRemint = [
      user(USER0, "open"),
      user(`${HASH_A}_1`, "first live"),
      user(`${HASH_A}_2`, "second live"),
    ];
    const reprocessed = remintCoveredLiveIdsWithBindings(clonedPostRemint, state);
    assert.deepEqual(
      reprocessed.messages.map((m) => m.id),
      [USER0, `${HASH_A}_1`, `${HASH_A}_2`],
      "re-passing cloned [A_1, A_2] must never drift into [A_2, A_3]",
    );
  });

  it("P1-4: assigns one shared minted base to sibling #tail sub-messages without clobbering bindings", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.lastPassIds = [USER0];

    const inbound: CoreMessage[] = [
      user(USER0, "open"),
      { id: `${HASH_A}#0`, role: "assistant", contentType: "tool-call", text: "c0" },
      { id: `${HASH_A}#1`, role: "assistant", contentType: "tool-call", text: "c1" },
    ];
    const res = remintCoveredLiveIdsWithBindings(inbound, state);
    assert.deepEqual(
      res.messages.map((m) => m.id),
      [USER0, `${HASH_A}_1#0`, `${HASH_A}_1#1`],
    );
    assert.deepEqual(res.bindings, { [HASH_A]: `${HASH_A}_1` });

    // Round-trip projection via applyRemintBindings must match 1:1.
    const projected = applyRemintBindings(inbound, {
      ...state,
      remintBindings: res.bindings,
    });
    assert.deepEqual(
      projected.map((m) => m.id),
      res.messages.map((m) => m.id),
    );
  });

  it("P0-2 & P1-5: processTurn exposes resolvedOriginalMessages and recommendNode uses current-turn bindings", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    cfg.preserveRecentMessages = 1;
    cfg.preserveRecentTokens = 0;
    cfg.compress.minCompressRange = 10;

    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.nextBlockId = 2;
    state.lastPassIds = [USER0];

    const u = user(USER0, "open");
    const b = user(HASH_B, "before reminted message with enough length for fold range");
    const a = { id: HASH_A, role: "assistant" as const, contentType: "text" as const, text: "reminted middle reply with plenty of text to fold" };
    const c = user(HASH_C, "after reminted message with enough length for fold range");
    const cReply = { id: "h_cccccccccccccc02", role: "assistant" as const, contentType: "text" as const, text: "closing reply for turn c" };
    const d = user("h_dddddddddddddddd", "latest tail");
    const rawInbound: CoreMessage[] = [u, b, a, c, cReply, d];

    // P1-5: comparing processTurn WITHOUT applyView vs WITH raw applyView on the SAME turn
    // where HASH_A is freshly reminted (state.remintBindings was undefined before this turn).
    const withoutApplyView = core.processTurn({
      messages: rawInbound,
      state,
      config: cfg,
      tokenCount: 50_000,
    });
    const withRawApplyView = core.processTurn({
      messages: rawInbound,
      applyView: rawInbound,
      state,
      config: cfg,
      tokenCount: 50_000,
    });
    assert.deepEqual(
      withRawApplyView.nudge?.compressibleRanges.map((r) => `${r.startRef}-${r.endRef}`),
      withoutApplyView.nudge?.compressibleRanges.map((r) => `${r.startRef}-${r.endRef}`),
      "recommendNode with raw applyView must see this turn's freshly minted remintBindings (KDD #12)",
    );

    // P0-2: resolvedOriginalMessages contains HASH_A_1 so collectBlockContent retrieves all 3 items.
    const resolved = withRawApplyView.resolvedOriginalMessages!;
    assert.ok(Array.isArray(resolved));
    assert.deepEqual(
      resolved.map((m) => m.id),
      [USER0, HASH_B, `${HASH_A}_1`, HASH_C, "h_cccccccccccccc02", "h_dddddddddddddddd"],
    );
    const refB = withRawApplyView.state.messageRefs.byRaw[HASH_B]!;
    const refC = withRawApplyView.state.messageRefs.byRaw[HASH_C]!;
    const applied = core.applyCompression({
      state: withRawApplyView.state,
      messages: resolved,
      config: cfg,
      ranges: [
        {
          startRef: refB,
          endRef: refC,
          summary:
            "Detailed summary covering message B, reminted assistant reply A_1, and follow-up message C verbatim.",
        },
      ],
    });
    assert.equal(
      applied.result.errors.length,
      0,
      `unexpected errors: ${JSON.stringify(applied.result.errors)}`,
    );
    assert.equal(applied.result.blocksCreated, 1, `warnings: ${JSON.stringify(applied.result.warnings)}`);
    const newBlock = applied.state.blocks.find((blk) => blk.blockId !== "b1")!;
    assert.deepEqual(newBlock.directMessageIds, [HASH_B, `${HASH_A}_1`, HASH_C]);
    const collected = collectBlockContent(applied.state, newBlock, resolved, { full: true });
    assert.equal(collected.count, 3, "collectBlockContent against resolvedOriginalMessages must include reminted A_1");
  });

  it("P0-1: separates a historical prefix echo from a same-turn trailing duplicate of the same content", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_000000000000060${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    for (let i = 0; i < ids.length; i++) {
      const ref = `m${String(i + 2).padStart(5, "0")}`;
      state.messageRefs.byRaw[ids[i]!] = ref;
      state.messageRefs.byRef[ref] = ids[i]!;
    }
    const laterU = "h_0000000000000690";
    state.messageRefs.byRaw[laterU] = "m00020";
    state.messageRefs.byRef["m00020"] = laterU;
    state.lastPassIds = [USER0, laterU];

    // Inbound contains BOTH the full historical prefix echo of b1 (indices 1..4)
    // AND a brand-new duplicate of ids[0] at the tail (index 6).
    const incoming: CoreMessage[] = [
      user(USER0, "open"),
      user(ids[0]!, "hist-1"),
      { id: ids[1]!, role: "assistant", contentType: "text", text: "hist-2" },
      user(ids[2]!, "hist-3"),
      { id: ids[3]!, role: "assistant", contentType: "text", text: "hist-4" },
      user(laterU, "newer turn"),
      user(ids[0]!, "hist-1"),
    ];
    const turn = core.processTurn({
      messages: incoming,
      state,
      config: cfg,
      tokenCount: 600,
    });
    // Prefix echo stays bare and is pruned; trailing duplicate is reminted and survives.
    const resolvedIds = turn.resolvedOriginalMessages!.map((m) => m.id);
    assert.equal(resolvedIds[1], ids[0], "historical prefix echo keeps bare id");
    assert.equal(resolvedIds[6], `${ids[0]}_1`, "trailing duplicate gets fresh _1 id");
    assert.ok(
      turn.messages.some((m) => m.id === `${ids[0]}_1`),
      `trailing duplicate ${ids[0]}_1 must survive on wire`,
    );
    assert.ok(
      !turn.messages.some((m) => m.id === ids[0]),
      `historical prefix echo ${ids[0]} must remain pruned`,
    );
  });

  it("P2-5: prune backstop retains covered signed lead functionCall even when signed ordinary text survives", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A, "h_res_a00000000001"]));
    const signedText: BiliMessage = {
      id: "h_txt_signed000001",
      role: "assistant",
      contentType: "text",
      text: "planning...",
      wireIndex: 1,
      googleThoughtSignature: "SIG-TXT",
      rawGoogleParts: [{ text: "planning...", thoughtSignature: "SIG-TXT" }],
    };
    const leadCall = signedCall(HASH_A, "call_a", 1, "SIG-CALL-A");
    const sibCall: BiliMessage = {
      id: HASH_B,
      role: "assistant",
      contentType: "tool-call",
      toolName: "manage_task",
      toolCallId: "call_b",
      text: "{}",
      wireIndex: 1,
      rawGoogleParts: [{ functionCall: { name: "manage_task", args: {}, id: "call_b" } }],
    };
    const resA: BiliMessage = {
      id: "h_res_a00000000001",
      role: "tool",
      contentType: "tool-result",
      toolName: "read_file",
      toolCallId: "call_a",
      text: "file a",
      wireIndex: 2,
    };
    const resB: BiliMessage = {
      id: "h_res_b00000000002",
      role: "tool",
      contentType: "tool-result",
      toolName: "manage_task",
      toolCallId: "call_b",
      text: "ok",
      wireIndex: 2,
    };
    const pruned = prune([user(USER0, "go"), signedText, leadCall, sibCall, resA, resB], state);
    const outIds = pruned.map((m) => m.id);
    assert.ok(outIds.includes(HASH_A), "covered signed lead functionCall must be retained for WC-028");
    assert.ok(outIds.includes("h_res_a00000000001"), "paired tool-result of retained signed lead must survive");
    const wire = coreToGoogle(pruned as BiliMessage[], { model: "gemini-4-neon-xhigh" });
    const modelParts = wire.find((c) => c.role === "model")!.parts;
    const firstCall = modelParts.find((p) => p.functionCall !== undefined);
    assert.equal(firstCall?.thoughtSignature, "SIG-CALL-A", "real signature preserved on leading functionCall");

    // P2-F: same batch when a signed thought ALSO survives — signedCallA must
    // still be protected so WC-028/WC-029 keep the real call signature intact.
    const rawWithThought: GoogleRequestBody = {
      contents: [
        { role: "user", parts: [{ text: "start" }] },
        {
          role: "model",
          parts: [
            { thought: true, text: "thinking", thoughtSignature: "SIG-THOUGHT" },
            { functionCall: { id: "c1", name: "read_file", args: { path: "a" } }, thoughtSignature: "SIG-CALL-A" },
            { functionCall: { id: "c2", name: "read_file", args: { path: "b" } } },
          ],
        },
        {
          role: "user",
          parts: [
            { functionResponse: { id: "c1", name: "read_file", response: { ok: true } } },
            { functionResponse: { id: "c2", name: "read_file", response: { ok: true } } },
          ],
        },
      ],
    };
    const { msgs: thoughtMsgs } = googleToCore(rawWithThought);
    const thoughtCallA = thoughtMsgs.find((m) => m.contentType === "tool-call" && m.toolCallId === "c1")!;
    const st2 = createInitialState();
    st2.blocks.push(activeBlock("b1", [thoughtCallA.id]));
    const pruned2 = prune(thoughtMsgs, st2);
    const rebuilt2 = coreToGoogle(pruned2 as typeof thoughtMsgs, { model: "gemini-4-neon-xhigh" });
    const firstCall2 = rebuilt2.find((c) => c.role === "model")!.parts.find((p) => p.functionCall !== undefined);
    assert.equal(firstCall2?.thoughtSignature, "SIG-CALL-A", "P2-F: real signature preserved on leading functionCall even when signed thought survives");
  });

  it("P0-A (counterexample A): unknown opening prompt + same-order full repeat NEVER swallows latest user turn", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_000000000000070${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.lastPassIds = ["h_0000000000000799"];

    const incoming: CoreMessage[] = [
      user("h_0000000000000788", "new: please repeat this sequence"),
      { id: ids[0]!, role: "assistant", contentType: "text", text: "ack" },
      user(ids[1]!, "repeat"),
      { id: ids[2]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[3]!, "go"),
    ];
    const turn = core.processTurn({ messages: incoming, state, config: cfg, tokenCount: 500 });
    const texts = turn.messages.map((m) => m.text ?? "");
    assert.ok(texts.some((t) => t.includes("go")), `latest user turn 'go' must survive: ${JSON.stringify(texts)}`);
    assert.ok(texts.some((t) => t.includes("repeat")), "repeated user turn must survive");
  });

  it("P0-A (counterexample B): cold restart without lastPassIds (maxRef===null) preserves legitimate bound duplicates", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const hist0 = "h_0000000000000800";
    const dupIds = [1, 2, 3].map((n) => `h_000000000000080${n}`);
    const anchor1 = "h_0000000000000891";
    const anchor2 = "h_0000000000000892";

    // Cold-restarted egress state: lastPassIds is undefined, b1's bare covered
    // ids were pruned from live view (so maxRef===null), while the 3 legitimate
    // _1 duplicates carry live refs after anchor1/anchor2.
    const coldState = createInitialState();
    coldState.blocks.push(activeBlock("b1", [hist0, ...dupIds]));
    coldState.remintBindings = Object.fromEntries(dupIds.map((id) => [id, `${id}_1`]));
    const liveEntries: Array<[string, string]> = [
      [USER0, "m00001"],
      [anchor1, "m00010"],
      [anchor2, "m00011"],
      [`${dupIds[0]}_1`, "m00012"],
      [`${dupIds[1]}_1`, "m00013"],
      [`${dupIds[2]}_1`, "m00014"],
    ];
    for (const [raw, ref] of liveEntries) {
      coldState.messageRefs.byRaw[raw] = ref;
      coldState.messageRefs.byRef[ref] = raw;
    }

    const incoming: CoreMessage[] = [
      user(USER0, "open"),
      user(anchor1, "fresh anchor 1"),
      { id: anchor2, role: "assistant", contentType: "text", text: "fresh anchor 2" },
      user(dupIds[0]!, "instruction-0"),
      { id: dupIds[1]!, role: "assistant", contentType: "text", text: "reply-1" },
      user(dupIds[2]!, "instruction-2"),
    ];
    const pass1 = core.processTurn({ messages: incoming, state: coldState, config: cfg, tokenCount: 1000 });
    assert.ok(
      pass1.messages.some((m) => (m.text ?? "").includes("instruction-2")),
      "cold restart pass 1 must keep legitimate bound duplicate instruction-2",
    );
    assert.equal(Object.keys(pass1.state.remintBindings ?? {}).length, 3);

    // Second pass (now with lastPassIds populated) must remain identical.
    const pass2 = core.processTurn({ messages: incoming, state: pass1.state, config: cfg, tokenCount: 1000 });
    assert.ok(
      pass2.messages.some((m) => (m.text ?? "").includes("instruction-2")),
      "cold restart pass 2 must keep legitimate bound duplicate instruction-2",
    );
    assert.equal(Object.keys(pass2.state.remintBindings ?? {}).length, 3);
  });

  it("P1-A: mixed [raw A, projected A_1] and same-turn dual A never produce duplicate ids", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.remintBindings = {
      [HASH_A]: `${HASH_A}_1`,
      [`${HASH_A}_1`]: `${HASH_A}_2`,
    };
    const [projectedA1] = applyRemintBindings([user(HASH_A, "a")], state);
    assert.equal(projectedA1!.id, `${HASH_A}_1`);
    const mixed = applyRemintBindings([user(HASH_A, "raw-a"), projectedA1!], state);
    const mixedIds = mixed.map((m) => m.id);
    assert.equal(new Set(mixedIds).size, mixedIds.length, `must never produce duplicate ids: ${JSON.stringify(mixedIds)}`);

    // Same-turn historical prefix echo + trailing duplicate:
    const dualState = createInitialState();
    dualState.blocks.push(activeBlock("b1", [HASH_A]));
    dualState.remintBindings = { [HASH_A]: `${HASH_A}_1` };
    const dual = applyRemintBindings(
      [user(USER0, "u"), user(HASH_A, "prefix"), user(HASH_B, "b"), user(HASH_A, "tail")],
      dualState,
    );
    assert.deepEqual(
      dual.map((m) => m.id),
      [USER0, HASH_A, HASH_B, `${HASH_A}_1`],
      "prefix echo stays bare while trailing duplicate projects to _1",
    );
  });

  it("P1-B: sibling #tail sub-messages make one unified keep-vs-mint decision when A#0 is in prior", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [`${HASH_A}#0`]));
    state.lastPassIds = [USER0, `${HASH_A}#0`];
    const res = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "open"),
        { id: `${HASH_A}#0`, role: "assistant", contentType: "tool-call", text: "c0" },
        { id: `${HASH_A}#1`, role: "assistant", contentType: "tool-call", text: "c1" },
        user(HASH_B, "after"),
      ],
      state,
    );
    assert.deepEqual(
      res.messages.map((m) => m.id),
      [USER0, `${HASH_A}#0`, `${HASH_A}#1`, HASH_B],
      "sibling #tail must stay unified with prior-held A#0 instead of splitting into A#0 + A_1#1",
    );
    assert.equal(res.bindings, undefined);
  });

  it("P1-C: self-heals a polluted 410-message session even when old covering blocks became inactive", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const state = createInitialState();
    const historyIds = Array.from(
      { length: 394 },
      (_, i) => `h_000000000004${String(i).padStart(4, "0")}`,
    );
    const tailIds = Array.from(
      { length: 15 },
      (_, i) => `h_000000000005${String(i).padStart(4, "0")}`,
    );
    const chunkSizes = [80, 80, 80, 80, 74];
    let offset = 0;
    const pollutedBindings: Record<string, string> = {};
    for (let b = 0; b < chunkSizes.length; b++) {
      const slice = historyIds.slice(offset, offset + chunkSizes[b]!);
      offset += chunkSizes[b]!;
      state.blocks.push({ ...activeBlock(`b${b + 1}`, slice), active: false });
      for (const id of slice) pollutedBindings[id] = `${id}_1`;
    }
    state.remintBindings = pollutedBindings;
    state.lastPassIds = [USER0, ...historyIds.map((id) => `${id}_1`), ...tailIds];

    const fullInbound: CoreMessage[] = [
      user(USER0, "open"),
      ...historyIds.map((id, i) =>
        i % 2 === 0
          ? user(id, `h-u-${i}`)
          : { id, role: "assistant" as const, contentType: "text" as const, text: `h-a-${i}` },
      ),
      ...tailIds.map((id, i) =>
        i % 2 === 0
          ? user(id, `t-u-${i}`)
          : { id, role: "assistant" as const, contentType: "text" as const, text: `t-a-${i}` },
      ),
    ];

    const turn = core.processTurn({ messages: fullInbound, state, config: cfg, tokenCount: 50_000 });
    assert.equal(turn.state.blocks.filter((b) => b.active).length, 5, "syncBlocks must re-activate all 5 self-healed blocks");
    assert.equal(turn.state.remintBindings, undefined, "all 394 polluted bindings must self-heal");
    assert.ok(turn.messages.length <= 25, `expected pruned view <= 25 msgs, got ${turn.messages.length}`);
  });

  it("P1-D: unified chain algorithm shows zero 511/512/513 discontinuity with known non-block historical messages inside", () => {
    const core = createCore();
    const cfg = defaultConfig(500_000);
    for (const count of [511, 512, 513]) {
      const state = createInitialState();
      const blockIds = Array.from(
        { length: count },
        (_, i) => `h_000000000006${String(i).padStart(4, "0")}`,
      );
      const midKnown = Array.from(
        { length: 5 },
        (_, i) => `h_000000000007${String(i).padStart(4, "0")}`,
      );
      state.blocks.push(activeBlock("b1", blockIds));
      let seq = 1;
      state.messageRefs.byRaw[USER0] = `m${String(seq++).padStart(5, "0")}`;
      for (let i = 0; i < 200; i++) {
        state.messageRefs.byRaw[blockIds[i]!] = `m${String(seq++).padStart(5, "0")}`;
      }
      for (const id of midKnown) {
        state.messageRefs.byRaw[id] = `m${String(seq++).padStart(5, "0")}`;
      }
      for (let i = 200; i < count; i++) {
        state.messageRefs.byRaw[blockIds[i]!] = `m${String(seq++).padStart(5, "0")}`;
      }
      const tailU = "h_0000000000079999";
      state.lastPassIds = [tailU];
      const inbound: CoreMessage[] = [
        user(USER0, "open"),
        ...blockIds.slice(0, 200).map((id) => user(id, "x")),
        ...midKnown.map((id) => user(id, "known-mid")),
        ...blockIds.slice(200).map((id) => user(id, "x")),
        user(tailU, "latest"),
      ];
      const turn = core.processTurn({ messages: inbound, state, config: cfg, tokenCount: 50_000 });
      assert.equal(
        turn.state.remintBindings,
        undefined,
        `count=${count} must not remint any historical block item across 5 known historical refs`,
      );
    }
  });

  it("P0-1: cold restart preserves all live _1 bindings across Pass 1, Pass 2 after appending Q&A, and 2nd cold restart across all anchor layouts", () => {
    const core = createCore();
    const cfg = defaultConfig(500_000);
    const layouts = [
      "opening+firstAnswer+twoFresh",
      "opening+firstAnswer",
      "freshAtZero",
      "directFromDupes",
    ] as const;

    for (const dupCount of [3, 129]) {
      for (const layout of layouts) {
        const firstAns = "h_0000000000090000";
        const dupIds = Array.from(
          { length: dupCount },
          (_, i) => `h_000000000009${String(i + 1).padStart(4, "0")}`,
        );
        const fresh1 = "h_0000000000099901";
        const fresh2 = "h_0000000000099902";

        const coldState = createInitialState();
        coldState.blocks.push(activeBlock("b1", [firstAns, ...dupIds]));
        coldState.remintBindings = Object.fromEntries(dupIds.map((id) => [id, `${id}_1`]));

        let seq = 1;
        const addRef = (raw: string) => {
          const ref = `m${String(seq++).padStart(5, "0")}`;
          coldState.messageRefs.byRaw[raw] = ref;
          coldState.messageRefs.byRef[ref] = raw;
        };

        const baseIncoming: CoreMessage[] = [];
        if (layout === "opening+firstAnswer+twoFresh") {
          addRef(USER0);
          addRef(fresh1);
          addRef(fresh2);
          baseIncoming.push(
            user(USER0, "open"),
            { id: firstAns, role: "assistant", contentType: "text", text: "first answer" },
            user(fresh1, "new user anchor"),
            { id: fresh2, role: "assistant", contentType: "text", text: "fresh anchor" },
          );
        } else if (layout === "opening+firstAnswer") {
          addRef(USER0);
          baseIncoming.push(
            user(USER0, "open"),
            { id: firstAns, role: "assistant", contentType: "text", text: "first answer" },
          );
        } else if (layout === "freshAtZero") {
          addRef(fresh1);
          baseIncoming.push(user(fresh1, "fresh anchor at 0"));
        }
        for (let i = 0; i < dupIds.length; i++) {
          const id = dupIds[i]!;
          addRef(`${id}_1`);
          baseIncoming.push(
            i % 2 === 0
              ? user(id, `dup-item-${i}`)
              : { id, role: "assistant", contentType: "text", text: `dup-item-${i}` },
          );
        }

        // Cold Pass 1
        const pass1 = core.processTurn({
          messages: baseIncoming,
          state: coldState,
          config: cfg,
          tokenCount: 5000,
        });
        assert.equal(
          pass1.messages.filter((m) => (m.text ?? "").includes("dup-item-")).length,
          dupCount,
          `Pass 1 failed for dupCount=${dupCount}, layout=${layout}`,
        );

        // Pass 2: append brand-new Q&A (reachesTail becomes false!)
        const withAppend: CoreMessage[] = [
          ...baseIncoming,
          user("h_0000000000099991", "appended user question"),
          { id: "h_0000000000099992", role: "assistant", contentType: "text", text: "appended model reply" },
        ];
        const pass2 = core.processTurn({
          messages: withAppend,
          state: pass1.state,
          config: cfg,
          tokenCount: 6000,
        });
        assert.equal(
          pass2.messages.filter((m) => (m.text ?? "").includes("dup-item-")).length,
          dupCount,
          `Pass 2 (after append) failed for dupCount=${dupCount}, layout=${layout}`,
        );
        assert.equal(Object.keys(pass2.state.remintBindings ?? {}).length, dupCount);

        // 2nd Cold Restart (drop lastPassIds again)
        const coldState2: CompressionState = {
          ...pass2.state,
          lastPassIds: undefined,
        };
        const pass3 = core.processTurn({
          messages: withAppend,
          state: coldState2,
          config: cfg,
          tokenCount: 6000,
        });
        assert.equal(
          pass3.messages.filter((m) => (m.text ?? "").includes("dup-item-")).length,
          dupCount,
          `2nd cold restart failed for dupCount=${dupCount}, layout=${layout}`,
        );
      }
    }
  });

  it("P0-3: cold restart disambiguates first-ever new trailing duplicate without reminting sandwiched old small blocks", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const ack = "h_00000000000a0001";
    const repeat = "h_00000000000a0002";
    const ok = "h_00000000000a0003";
    const go = "h_00000000000a0004";
    const recent = "h_00000000000a0010";
    const now = "h_00000000000a0011";
    const ready = "h_00000000000a0012";

    // Cold egress state: lastPassIds===undefined, remintBindings===undefined,
    // messageRefs.byRaw restored from live view [initial, recent, now].
    const coldState = createInitialState();
    coldState.blocks.push(activeBlock("b1", [ack, repeat, ok, go]));
    for (const [id, ref] of [
      [USER0, "m00001"],
      [recent, "m00004"],
      [now, "m00005"],
    ] as const) {
      coldState.messageRefs.byRaw[id] = ref;
      coldState.messageRefs.byRef[ref] = id;
    }

    const incoming: CoreMessage[] = [
      user(USER0, "initial"),
      { id: ack, role: "assistant", contentType: "text", text: "ack" },
      user(repeat, "repeat"),
      { id: ok, role: "assistant", contentType: "text", text: "ok" },
      user(recent, "recent"),
      { id: now, role: "assistant", contentType: "text", text: "now" },
      { id: ready, role: "assistant", contentType: "text", text: "ready" },
      user(go, "go"),
    ];
    const pass1 = core.processTurn({ messages: incoming, state: coldState, config: cfg, tokenCount: 1000 });
    assert.ok(
      pass1.messages.some((m) => (m.text ?? "").includes("go")),
      "cold restart pass 1 must preserve new trailing duplicate 'go'",
    );
    assert.equal(pass1.state.remintBindings?.[go], `${go}_1`);

    const pass2 = core.processTurn({ messages: incoming, state: pass1.state, config: cfg, tokenCount: 1000 });
    assert.ok(
      pass2.messages.some((m) => (m.text ?? "").includes("go")),
      "cold restart pass 2 must stay consistent and keep 'go'",
    );

    // Negative check: an old 1-msg block b2 sandwiched BEFORE live tail(m00022)
    // must NOT be falsely reminted on cold reload.
    const smallX = "h_00000000000a0055";
    const coldSandwiched = createInitialState();
    coldSandwiched.blocks.push(activeBlock("b1", [ack, repeat, ok]));
    coldSandwiched.blocks.push(activeBlock("b2", [smallX]));
    for (const [id, ref] of [
      [USER0, "m00001"],
      [recent, "m00012"],
      [now, "m00022"],
    ] as const) {
      coldSandwiched.messageRefs.byRaw[id] = ref;
      coldSandwiched.messageRefs.byRef[ref] = id;
    }
    const sandTurn = core.processTurn({
      messages: [
        user(USER0, "initial"),
        { id: ack, role: "assistant", contentType: "text", text: "ack" },
        user(repeat, "repeat"),
        { id: ok, role: "assistant", contentType: "text", text: "ok" },
        user(recent, "mid"),
        user(smallX, "old-small-folded"),
        { id: now, role: "assistant", contentType: "text", text: "live-tail" },
      ],
      state: coldSandwiched,
      config: cfg,
      tokenCount: 1000,
    });
    assert.equal(sandTurn.state.remintBindings, undefined, "sandwiched small block before live tail must NOT be reminted");
    assert.ok(!sandTurn.messages.some((m) => (m.text ?? "").includes("old-small-folded")));
  });

  it("P1-1: unknown opening + repeated 4-msg sequence + two brand-new trailing messages preserves all 4 repeats", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_00000000000b000${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    state.lastPassIds = ["h_00000000000b0099"];

    const incoming: CoreMessage[] = [
      user("h_00000000000b0088", "new: please repeat this exact sequence"),
      { id: ids[0]!, role: "assistant", contentType: "text", text: "ack" },
      user(ids[1]!, "repeat"),
      { id: ids[2]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[3]!, "go"),
      { id: "h_00000000000b0091", role: "assistant", contentType: "text", text: "done" },
      user("h_00000000000b0092", "finally"),
    ];
    const turn = core.processTurn({ messages: incoming, state, config: cfg, tokenCount: 800 });
    const texts = turn.messages.map((m) => m.text ?? "");
    for (const label of ["ack", "repeat", "ok", "go", "done", "finally"]) {
      assert.ok(
        texts.some((t) => t.includes(label)),
        `expected '${label}' to survive, got ${JSON.stringify(texts)}`,
      );
    }
  });

  it("P1-4: active+retired block NEVER triggers echo suppression or binding self-healing", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_00000000000c000${n}`);
    const state = createInitialState();
    state.blocks.push({ ...activeBlock("b1", ids), active: true, retired: true });
    state.remintBindings = Object.fromEntries(ids.map((id) => [id, `${id}_1`]));
    state.lastPassIds = [USER0, ...ids.map((id) => `${id}_1`), HASH_C];
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;

    const incoming: CoreMessage[] = [
      user(USER0, "open"),
      ...ids.map((id, i) => user(id, `retired-live-${i}`)),
      user(HASH_C, "tail"),
    ];
    const turn = core.processTurn({ messages: incoming, state, config: cfg, tokenCount: 800 });
    assert.equal(
      turn.messages.filter((m) => (m.text ?? "").includes("retired-live-")).length,
      4,
      "active+retired block has no summary carrier and must NEVER self-heal away bound live messages",
    );
    assert.equal(Object.keys(turn.state.remintBindings ?? {}).length, 4);
  });

  it("P1-2: processTurn Pass A pre-reserves pinned/non-moving targets so mixed [raw A, pinned A_1] never yields [A_1, A_1]", () => {
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", [HASH_A]));
    state.remintBindings = {
      [HASH_A]: `${HASH_A}_1`,
      [`${HASH_A}_1`]: `${HASH_A}_2`,
    };
    state.lastPassIds = [USER0, `${HASH_A}_1`, `${HASH_A}_2`];
    const [pinnedA1] = applyRemintBindings([user(HASH_A, "already-projected")], state);
    assert.equal(pinnedA1!.id, `${HASH_A}_1`);

    const mixedRes = remintCoveredLiveIdsWithBindings(
      [user(USER0, "open"), user(HASH_A, "raw-a"), pinnedA1!],
      state,
    );
    const mixedIds = mixedRes.messages.map((m) => m.id);
    assert.equal(
      new Set(mixedIds).size,
      mixedIds.length,
      `Pass A must never collide mixed [raw A, pinned A_1] into duplicates: ${JSON.stringify(mixedIds)}`,
    );

    // Also verify cloned [raw A, A_1] under single binding { A: A_1 } never collides.
    const singleState = createInitialState();
    singleState.blocks.push(activeBlock("b1", [HASH_A]));
    singleState.remintBindings = { [HASH_A]: `${HASH_A}_1` };
    singleState.lastPassIds = [USER0, `${HASH_A}_1`];
    const clonedRes = remintCoveredLiveIdsWithBindings(
      [user(USER0, "open"), user(HASH_A, "raw-a"), user(`${HASH_A}_1`, "cloned-a1")],
      singleState,
    );
    const clonedIds = clonedRes.messages.map((m) => m.id);
    assert.equal(
      new Set(clonedIds).size,
      clonedIds.length,
      `cloned [raw A, A_1] must never collide into [A_1, A_1]: ${JSON.stringify(clonedIds)}`,
    );
  });

  it("P1-3: un-suffixed head A + A#p1 sibling parts stay unified in both keep and mint directions", () => {
    // Direction 1: head `A` is in prior, sibling `A#p1` is not -> BOTH stay bare.
    const keepState = createInitialState();
    keepState.blocks.push(activeBlock("b1", [HASH_A]));
    keepState.lastPassIds = [USER0, HASH_A];
    const kept = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "open"),
        { id: HASH_A, role: "assistant", contentType: "text", text: "head part" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "part 1" },
        user(HASH_B, "after"),
      ],
      keepState,
    );
    assert.deepEqual(
      kept.messages.map((m) => m.id),
      [USER0, HASH_A, `${HASH_A}#p1`, HASH_B],
      "un-suffixed head A in prior must keep sibling A#p1 unified without splitting into A / A_1#p1",
    );
    assert.equal(kept.bindings, undefined);

    // Direction 2: sibling `A#p1` is in prior, head `A` is not -> BOTH stay bare.
    const keepReverse = createInitialState();
    keepReverse.blocks.push(activeBlock("b1", [HASH_A]));
    keepReverse.lastPassIds = [USER0, `${HASH_A}#p1`];
    const keptRev = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "open"),
        { id: HASH_A, role: "assistant", contentType: "text", text: "head part" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "part 1" },
        user(HASH_B, "after"),
      ],
      keepReverse,
    );
    assert.deepEqual(
      keptRev.messages.map((m) => m.id),
      [USER0, HASH_A, `${HASH_A}#p1`, HASH_B],
    );
    assert.equal(keptRev.bindings, undefined);

    // Direction 3: brand-new duplicate `[A, A#p1]` (neither in prior) -> BOTH mint onto A_1 / A_1#p1.
    const mintState = createInitialState();
    mintState.blocks.push(activeBlock("b1", [HASH_A]));
    mintState.lastPassIds = [USER0];
    const minted = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "open"),
        { id: HASH_A, role: "assistant", contentType: "text", text: "head part" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "part 1" },
        user(HASH_B, "after"),
      ],
      mintState,
    );
    assert.deepEqual(
      minted.messages.map((m) => m.id),
      [USER0, `${HASH_A}_1`, `${HASH_A}_1#p1`, HASH_B],
    );
    assert.deepEqual(minted.bindings, { [HASH_A]: `${HASH_A}_1` });
  });

  it("R4 P0-1: short 2-message interleaved request NEVER wipes 3/129/394 established remintBindings on subsequent full replay", () => {
    const core = createCore();
    const cfg = defaultConfig(500_000);
    for (const count of [3, 129, 394]) {
      const firstAns = "h_00000000000d0000";
      const dupIds = Array.from(
        { length: count },
        (_, i) => `h_00000000000d${String(i + 1).padStart(4, "0")}`,
      );
      const fresh1 = "h_00000000000d9901";
      const fresh2 = "h_00000000000d9902";
      const latestU = "h_00000000000d9903";
      const latestM = "h_00000000000d9904";

      const coldState = createInitialState();
      coldState.blocks.push(activeBlock("b1", [firstAns, ...dupIds]));
      coldState.remintBindings = Object.fromEntries(dupIds.map((id) => [id, `${id}_1`]));
      let seq = 1;
      const addRef = (raw: string) => {
        const ref = `m${String(seq++).padStart(5, "0")}`;
        coldState.messageRefs.byRaw[raw] = ref;
        coldState.messageRefs.byRef[ref] = raw;
      };
      addRef(USER0);
      addRef(fresh1);
      addRef(fresh2);
      for (const id of dupIds) addRef(`${id}_1`);

      const fullHistory: CoreMessage[] = [
        user(USER0, "open"),
        { id: firstAns, role: "assistant", contentType: "text", text: "first answer" },
        user(fresh1, "new user"),
        { id: fresh2, role: "assistant", contentType: "text", text: "fresh anchor" },
        ...dupIds.map((id, i) =>
          i % 2 === 0
            ? user(id, `short-guard-item-${i}`)
            : { id, role: "assistant", contentType: "text", text: `short-guard-item-${i}` },
        ),
        user(latestU, "latest q"),
        { id: latestM, role: "assistant", contentType: "text", text: "latest a" },
      ];

      // Turn 1: full history after cold restore.
      const t1 = core.processTurn({ messages: fullHistory, state: coldState, config: cfg, tokenCount: 5000 });
      assert.equal(t1.messages.filter((m) => (m.text ?? "").includes("short-guard-item-")).length, count);

      // Turn 2: interleaved 2-message short main-loop request (omits history).
      const tShort = core.processTurn({
        messages: [
          user(fresh1, "new user"),
          { id: fresh2, role: "assistant", contentType: "text", text: "fresh anchor" },
        ],
        state: t1.state,
        config: cfg,
        tokenCount: 500,
      });
      assert.equal(
        Object.keys(tShort.state.remintBindings ?? {}).length,
        count,
        `short 2-msg request must preserve all ${count} established bindings`,
      );

      // Turn 3: full replay resumes — all count messages must remain visible.
      const t3 = core.processTurn({ messages: fullHistory, state: tShort.state, config: cfg, tokenCount: 5000 });
      assert.equal(
        t3.messages.filter((m) => (m.text ?? "").includes("short-guard-item-")).length,
        count,
        `full replay after short 2-msg turn must keep all ${count} legitimate messages visible`,
      );
      assert.equal(Object.keys(t3.state.remintBindings ?? {}).length, count);
    }
  });

  it("R4 P0-2: cold restart with sole live anchor truncated to index 0 preserves trailing duplicate user prompt", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const ack = "h_00000000000e0001";
    const repeat = "h_00000000000e0002";
    const ok = "h_00000000000e0003";
    const go = "h_00000000000e0004";
    const now = "h_00000000000e0011";
    const ready = "h_00000000000e0012";

    const coldState = createInitialState();
    coldState.blocks.push(activeBlock("b1", [ack, repeat, ok, go]));
    // Cold state restored from live view: `now` has ref m00005 (> 1, post-opening).
    coldState.messageRefs.byRaw[now] = "m00005";
    coldState.messageRefs.byRef["m00005"] = now;

    const truncatedIncoming: CoreMessage[] = [
      { id: now, role: "assistant", contentType: "text", text: "now" },
      { id: ready, role: "assistant", contentType: "text", text: "ready" },
      user(go, "go"),
    ];
    const pass1 = core.processTurn({ messages: truncatedIncoming, state: coldState, config: cfg, tokenCount: 1000 });
    assert.ok(pass1.messages.some((m) => (m.text ?? "").includes("go")), "cold pass 1 with index-0 live anchor m00005 must preserve 'go'");
    assert.equal(pass1.state.remintBindings?.[go], `${go}_1`);

    const pass2 = core.processTurn({ messages: truncatedIncoming, state: pass1.state, config: cfg, tokenCount: 1000 });
    assert.ok(pass2.messages.some((m) => (m.text ?? "").includes("go")), "cold pass 2 must continue preserving 'go'");

    // Negative check: original opening pin m00001 at index 0 followed directly by a
    // 1-msg folded block must NOT be falsely minted on cold reload.
    const pinOnlyState = createInitialState();
    pinOnlyState.blocks.push(activeBlock("b1", [go]));
    pinOnlyState.messageRefs.byRaw[USER0] = "m00001";
    pinOnlyState.messageRefs.byRef["m00001"] = USER0;
    const pinTurn = core.processTurn({
      messages: [user(USER0, "open"), user(go, "go")],
      state: pinOnlyState,
      config: cfg,
      tokenCount: 500,
    });
    assert.equal(pinTurn.state.remintBindings, undefined, "opening pin m00001 at index 0 must not falsely mint a directly following folded block");
  });

  it("R4 P0-3: subsequent Q&A appends on Turn 2, Turn 3, and Turn 4 NEVER retroactively self-heal legitimate bindings (requires maxRef < tail < targetRef)", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const ids = [1, 2, 3, 4].map((n) => `h_00000000000f000${n}`);
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    // Old bare refs m00002..m00005 still exist in messageRefs (warm unified DB).
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    ids.forEach((id, i) => {
      const ref = `m${String(i + 2).padStart(5, "0")}`;
      state.messageRefs.byRaw[id] = ref;
      state.messageRefs.byRef[ref] = id;
    });
    state.lastPassIds = [USER0];
    state.remintBindings = Object.fromEntries(ids.map((id) => [id, `${id}_1`]));

    const base: CoreMessage[] = [
      user(USER0, "original"),
      { id: ids[0]!, role: "assistant", contentType: "text", text: "ack" },
      user(ids[1]!, "repeat"),
      { id: ids[2]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[3]!, "go"),
    ];
    const t1 = core.processTurn({ messages: base, state, config: cfg, tokenCount: 1000 });
    assert.equal(Object.keys(t1.state.remintBindings ?? {}).length, 4);

    const req2: CoreMessage[] = [
      ...base,
      { id: "h_00000000000f0011", role: "assistant", contentType: "text", text: "new ack" },
      user("h_00000000000f0012", "new question"),
    ];
    const t2 = core.processTurn({ messages: req2, state: t1.state, config: cfg, tokenCount: 1200 });
    assert.equal(Object.keys(t2.state.remintBindings ?? {}).length, 4);

    const req3: CoreMessage[] = [
      ...req2,
      { id: "h_00000000000f0013", role: "assistant", contentType: "text", text: "extra" },
      user("h_00000000000f0014", "continue"),
    ];
    const t3 = core.processTurn({ messages: req3, state: t2.state, config: cfg, tokenCount: 1400 });
    assert.equal(Object.keys(t3.state.remintBindings ?? {}).length, 4, "Turn 3 append must NEVER revoke legitimate bindings");
    for (const label of ["ack", "repeat", "ok", "go"]) {
      assert.ok(t3.messages.some((m) => (m.text ?? "").includes(label)), `Turn 3 must keep '${label}'`);
    }

    // Positive check: genuine double-minting where a tail ref m00050 sits STRICTLY
    // BETWEEN bare maxRef (m00005) and polluted targets (m00051..m00054) STILL self-heals!
    const polluted = createInitialState();
    polluted.blocks.push(activeBlock("b1", ids));
    polluted.messageRefs.byRaw[USER0] = "m00001";
    polluted.messageRefs.byRef["m00001"] = USER0;
    ids.forEach((id, i) => {
      const bareRef = `m${String(i + 2).padStart(5, "0")}`;
      polluted.messageRefs.byRaw[id] = bareRef;
      polluted.messageRefs.byRef[bareRef] = id;
    });
    const tailAnchor = "h_00000000000f0099";
    polluted.messageRefs.byRaw[tailAnchor] = "m00050";
    polluted.messageRefs.byRef["m00050"] = tailAnchor;
    ids.forEach((id, i) => {
      const pollRef = `m${String(51 + i).padStart(5, "0")}`;
      polluted.messageRefs.byRaw[`${id}_1`] = pollRef;
      polluted.messageRefs.byRef[pollRef] = `${id}_1`;
    });
    polluted.remintBindings = Object.fromEntries(ids.map((id) => [id, `${id}_1`]));
    polluted.lastPassIds = [USER0, ...ids.map((id) => `${id}_1`), tailAnchor];
    const healed = core.processTurn({
      messages: [...base, user(tailAnchor, "intervening tail")],
      state: polluted,
      config: cfg,
      tokenCount: 1500,
    });
    assert.equal(healed.state.remintBindings, undefined, "genuine double-minting (maxRef < tailRef < targetRef) must still self-heal");
  });

  it("R4 P1-2: unknown opening prompt followed by a common previously-seen reply ('done') NEVER swallows repeated turns", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_000000000010000${n}`);
    const commonDone = "h_0000000000100091";
    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    ids.forEach((id, i) => {
      const ref = `m${String(i + 2).padStart(5, "0")}`;
      state.messageRefs.byRaw[id] = ref;
      state.messageRefs.byRef[ref] = id;
    });
    // Previously seen common reply `done` carries a live ref strictly after b1!
    state.messageRefs.byRaw[commonDone] = "m00020";
    state.messageRefs.byRef["m00020"] = commonDone;
    state.lastPassIds = [commonDone];

    const incoming: CoreMessage[] = [
      user("h_0000000000100088", "brand new unknown opening prompt"),
      { id: ids[0]!, role: "assistant", contentType: "text", text: "ack" },
      user(ids[1]!, "repeat"),
      { id: ids[2]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[3]!, "go"),
      { id: commonDone, role: "assistant", contentType: "text", text: "done" },
      user("h_0000000000100092", "finally"),
    ];
    const turn = core.processTurn({ messages: incoming, state, config: cfg, tokenCount: 800 });
    const texts = turn.messages.map((m) => m.text ?? "");
    for (const label of ["ack", "repeat", "ok", "go", "done", "finally"]) {
      assert.ok(texts.some((t) => t.includes(label)), `expected '${label}' to survive despite old ref on 'done'`);
    }
  });

  it("R4 P1-3 & P1-4: cloned subset projection never drifts, [A,A,A] stays distinct, and repeated [U, A, A#p1, A, A#p1, X] never splits across k values", () => {
    // 1. P1-3: structuredClone([A_1]) under { A: A_1, A_1: A_2 } must NOT drift to A_2.
    const chainState = createInitialState();
    chainState.blocks.push(activeBlock("b1", [HASH_A]));
    chainState.remintBindings = { [HASH_A]: `${HASH_A}_1`, [`${HASH_A}_1`]: `${HASH_A}_2` };
    const clonedSingle = structuredClone([user(`${HASH_A}_1`, "already projected")]) as CoreMessage[];
    assert.deepEqual(
      applyRemintBindings(clonedSingle, chainState).map((m) => m.id),
      [`${HASH_A}_1`],
      "structuredClone([A_1]) must stay A_1 instead of drifting to A_2",
    );
    // Full raw pair [A, A_1] still projects cleanly to [A_1, A_2], and cloned [A_1, A_2] is idempotent.
    const rawPair = [user(HASH_A, "first"), user(`${HASH_A}_1`, "second")];
    const projPair = applyRemintBindings(rawPair, chainState);
    assert.deepEqual(projPair.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`]);
    assert.deepEqual(
      applyRemintBindings(structuredClone(projPair) as CoreMessage[], chainState).map((m) => m.id),
      [`${HASH_A}_1`, `${HASH_A}_2`],
    );

    // 2. P1-3: [A, A, A] in applyRemintBindings projects trailing copy, never index 0.
    const tripleState = createInitialState();
    tripleState.remintBindings = { [HASH_A]: `${HASH_A}_1` };
    assert.deepEqual(
      applyRemintBindings(
        [user(HASH_A, "c0"), user(HASH_A, "c1"), user(HASH_A, "c2")],
        tripleState,
      ).map((m) => m.id),
      [HASH_A, HASH_A, `${HASH_A}_1`],
    );

    // 3. P1-4: repeated multi-part pairs [U, A, A#p1, A, A#p1, X] with neither in prior
    // must yield [U, A_1, A_1#p1, A_2, A_2#p1, X] (never A_2 / A_3#p1 split!).
    const dupPairState = createInitialState();
    dupPairState.blocks.push(activeBlock("b1", [HASH_A, `${HASH_A}#p1`]));
    dupPairState.lastPassIds = [USER0, HASH_B];
    const dupPairs = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "u"),
        { id: HASH_A, role: "assistant", contentType: "text", text: "pair-1-head" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool_call", text: "pair-1-tail" },
        { id: HASH_A, role: "assistant", contentType: "text", text: "pair-2-head" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool_call", text: "pair-2-tail" },
        user(HASH_B, "x"),
      ],
      dupPairState,
    );
    assert.deepEqual(
      dupPairs.messages.map((m) => m.id),
      [USER0, `${HASH_A}_1`, `${HASH_A}_1#p1`, `${HASH_A}_2`, `${HASH_A}_2#p1`, HASH_B],
      "repeated multi-part occurrences must stay paired per occurrence (A_1/A_1#p1 and A_2/A_2#p1)",
    );

    // 4. P1-4: first pair held in prior (`lastPassIds = [U, A]`), second pair new ->
    // first pair stays unified bare `[A, A#p1]`, second pair mints `[A_1, A_1#p1]`!
    const onePriorState = createInitialState();
    onePriorState.blocks.push(activeBlock("b1", [HASH_A, `${HASH_A}#p1`]));
    onePriorState.lastPassIds = [USER0, HASH_A];
    const onePrior = remintCoveredLiveIdsWithBindings(
      [
        user(USER0, "u"),
        { id: HASH_A, role: "assistant", contentType: "text", text: "pair-1-head" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool_call", text: "pair-1-tail" },
        { id: HASH_A, role: "assistant", contentType: "text", text: "pair-2-head" },
        { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool_call", text: "pair-2-tail" },
        user(HASH_B, "x"),
      ],
      onePriorState,
    );
    assert.deepEqual(
      onePrior.messages.map((m) => m.id),
      [USER0, HASH_A, `${HASH_A}#p1`, `${HASH_A}_1`, `${HASH_A}_1#p1`, HASH_B],
      "prior-held first occurrence stays bare while second occurrence mints cleanly as A_1/A_1#p1",
    );
  });

  it("R5 P0-B: repeated old reply ('done' / 'before') never retroactively revokes verified bindings on Turn 2/3", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const ids = [1, 2, 3, 4].map((n) => `h_000000000020000${n}`);
    const oldDone = "h_0000000000200006";
    const oldBefore = "h_0000000000200007";
    const newQ = "h_0000000000200008";
    const newCont = "h_0000000000200009";

    const state = createInitialState();
    state.blocks.push(activeBlock("b1", ids));
    state.messageRefs.byRaw[USER0] = "m00001";
    state.messageRefs.byRef["m00001"] = USER0;
    ids.forEach((id, i) => {
      const ref = `m${String(i + 2).padStart(5, "0")}`;
      state.messageRefs.byRaw[id] = ref;
      state.messageRefs.byRef[ref] = id;
    });
    state.messageRefs.byRaw[oldDone] = "m00006";
    state.messageRefs.byRef["m00006"] = oldDone;
    state.messageRefs.byRaw[oldBefore] = "m00007";
    state.messageRefs.byRef["m00007"] = oldBefore;
    state.lastPassIds = [USER0, oldDone, oldBefore];

    // Turn 1: re-execute original -> ack -> repeat -> ok -> go -> mints m00008..m00011.
    const t1Msgs: CoreMessage[] = [
      user(USER0, "original"),
      { id: ids[0]!, role: "assistant", contentType: "text", text: "ack" },
      user(ids[1]!, "repeat"),
      { id: ids[2]!, role: "assistant", contentType: "text", text: "ok" },
      user(ids[3]!, "go"),
    ];
    const t1 = core.processTurn({ messages: t1Msgs, state, config: cfg, tokenCount: 500 });
    assert.equal(Object.keys(t1.state.remintBindings ?? {}).length, 4, "Turn 1 mints 4 bindings");
    for (const id of ids) {
      assert.equal(t1.state.remintProvenance?.[id], `v:${id}_1`, "Turn 1 stamps verified provenance");
    }

    // Turn 2: model repeats old 'done' (m00006, 5 < 6 < 8..11) + new question.
    const t2Msgs: CoreMessage[] = [
      ...t1Msgs,
      { id: oldDone, role: "assistant", contentType: "text", text: "done" },
      user(newQ, "new question"),
    ];
    const t2 = core.processTurn({ messages: t2Msgs, state: t1.state, config: cfg, tokenCount: 700 });
    assert.equal(Object.keys(t2.state.remintBindings ?? {}).length, 4, "Turn 2 repeated 'done' must keep all 4 bindings");
    for (const id of ids) {
      assert.ok(t2.messages.some((m) => m.id === `${id}_1`), `Turn 2 must keep ${id}_1 visible`);
    }

    // Turn 3: 'done' is now in lastPassIds too, AND old 'before' (m00007) also repeats!
    const t3Msgs: CoreMessage[] = [
      ...t2Msgs,
      user(oldBefore, "before"),
      { id: newCont, role: "assistant", contentType: "text", text: "continue" },
    ];
    const t3 = core.processTurn({ messages: t3Msgs, state: t2.state, config: cfg, tokenCount: 900 });
    assert.equal(Object.keys(t3.state.remintBindings ?? {}).length, 4, "Turn 3 must keep all 4 verified bindings");
    for (const id of ids) {
      assert.ok(t3.messages.some((m) => m.id === `${id}_1`), `Turn 3 must keep ${id}_1 visible`);
    }
  });

  it("R5 P2-B: preserves absent slots of the same root while pruning dead unattested bindings in active & inactive states", () => {
    // 1. Same-root partial presence: { A: A_1, A_1: A_2 } with live refs (only A covered);
    //    [A, X] must keep both A -> A_1 and absent slot A_1 -> A_2.
    const sChain = createInitialState();
    sChain.blocks.push(activeBlock("b1", [HASH_A]));
    sChain.remintBindings = { [HASH_A]: `${HASH_A}_1`, [`${HASH_A}_1`]: `${HASH_A}_2` };
    sChain.messageRefs.byRaw[`${HASH_A}_1`] = "m00010";
    sChain.messageRefs.byRef["m00010"] = `${HASH_A}_1`;
    sChain.messageRefs.byRaw[`${HASH_A}_2`] = "m00011";
    sChain.messageRefs.byRef["m00011"] = `${HASH_A}_2`;
    sChain.lastPassIds = [HASH_B];
    const rPartial = remintCoveredLiveIdsWithBindings([user(HASH_A, "a"), user(HASH_B, "x")], sChain);
    assert.deepEqual(
      rPartial.bindings,
      { [HASH_A]: `${HASH_A}_1`, [`${HASH_A}_1`]: `${HASH_A}_2` },
      "absent slot A_1 -> A_2 must survive when sibling A appears in [A, X]",
    );
    // When both A and A_1 are covered (headCovered collapse), alignedTargetByRawBase maps A -> A_2
    // and does NOT keep a duplicate A_1 -> A_2 entry colliding on target A_2.
    const sCollapse = createInitialState();
    sCollapse.blocks.push(activeBlock("b1", [HASH_A, `${HASH_A}_1`]));
    sCollapse.remintBindings = { [HASH_A]: `${HASH_A}_1`, [`${HASH_A}_1`]: `${HASH_A}_2` };
    sCollapse.messageRefs.byRaw[`${HASH_A}_2`] = "m00011";
    sCollapse.messageRefs.byRef["m00011"] = `${HASH_A}_2`;
    sCollapse.lastPassIds = [HASH_B];
    const rCollapse = remintCoveredLiveIdsWithBindings([user(HASH_A, "a"), user(HASH_B, "x")], sCollapse);
    assert.deepEqual(
      rCollapse.bindings,
      { [HASH_A]: `${HASH_A}_2` },
      "head-covered collapse must map A -> A_2 cleanly without keeping duplicate target A_1 -> A_2",
    );

    // 2. Dead unattested binding (no live ref, no provenance) must be dropped on [X, Y] for BOTH active & inactive blocks.
    for (const active of [true, false]) {
      const sDead = createInitialState();
      const blk = activeBlock("b1", [HASH_A]);
      blk.active = active;
      sDead.blocks.push(blk);
      sDead.remintBindings = { [HASH_A]: `${HASH_A}_1` };
      sDead.lastPassIds = [HASH_B, HASH_C];
      const rDead = remintCoveredLiveIdsWithBindings([user(HASH_B, "x"), user(HASH_C, "y")], sDead);
      assert.equal(
        rDead.bindings,
        undefined,
        `dead unattested binding A->A_1 must be pruned on [X, Y] when active=${active}`,
      );
    }
  });

  it("R5 P1-B: applyRemintBindings and processTurn resolve cloned subsets, mixed pinned arrays, and seated chains identically", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);
    const makeChainState = () => {
      const s = createInitialState();
      s.blocks.push(activeBlock("b1", [HASH_A]));
      s.remintBindings = { [HASH_A]: `${HASH_A}_1`, [`${HASH_A}_1`]: `${HASH_A}_2` };
      s.remintProvenance = {
        [HASH_A]: `v:${HASH_A}_1`,
        [`${HASH_A}_1`]: `v:${HASH_A}_2`,
      };
      s.lastPassIds = [USER0];
      return s;
    };

    const s0 = makeChainState();
    const projectedSingle = applyRemintBindings([user(HASH_A, "a")], s0);
    assert.deepEqual(projectedSingle.map((m) => m.id), [`${HASH_A}_1`]);

    // 1. Cloned subset [A_1] under { A: A_1, A_1: A_2 } must stay [A_1] in BOTH APIs.
    const clonedSingle = structuredClone(projectedSingle) as CoreMessage[];
    assert.deepEqual(applyRemintBindings(clonedSingle, makeChainState()).map((m) => m.id), [`${HASH_A}_1`]);
    assert.deepEqual(
      core.processTurn({ messages: structuredClone(projectedSingle) as CoreMessage[], state: makeChainState(), config: cfg, tokenCount: 200 }).resolvedOriginalMessages!.map((m) => m.id),
      [`${HASH_A}_1`],
      "processTurn must match applyRemintBindings on cloned [A_1]",
    );

    // 2. Mixed [raw A, pinned A_1] and [pinned A_1, raw A] stay [A, A_1] / [A_1, A] in BOTH APIs.
    const pinnedA1 = projectedSingle[0]!;
    const mixed1 = [user(HASH_A, "raw-a"), pinnedA1];
    assert.deepEqual(applyRemintBindings(mixed1, makeChainState()).map((m) => m.id), [HASH_A, `${HASH_A}_1`]);
    assert.deepEqual(
      core.processTurn({ messages: [user(HASH_A, "raw-a"), pinnedA1], state: makeChainState(), config: cfg, tokenCount: 200 }).resolvedOriginalMessages!.map((m) => m.id),
      [HASH_A, `${HASH_A}_1`],
      "processTurn must match applyRemintBindings on [raw A, pinned A_1]",
    );
    const mixed2 = [pinnedA1, user(HASH_A, "raw-a")];
    assert.deepEqual(applyRemintBindings(mixed2, makeChainState()).map((m) => m.id), [`${HASH_A}_1`, HASH_A]);
    assert.deepEqual(
      core.processTurn({ messages: [pinnedA1, user(HASH_A, "raw-a")], state: makeChainState(), config: cfg, tokenCount: 200 }).resolvedOriginalMessages!.map((m) => m.id),
      [`${HASH_A}_1`, HASH_A],
      "processTurn must match applyRemintBindings on [pinned A_1, raw A]",
    );

    // 3. Cross-entry idempotency: when a genuinely new 3rd copy [A, A_1, A_2]
    //    arrives in processTurn, it mints [A_1, A_2, A_3] with updated bindings;
    //    thereafter project(raw), project(clone(project(raw))), and
    //    processTurn(clone(project(raw))).resolvedOriginalMessages ALL agree!
    const rawTriple = [user(HASH_A, "0"), user(`${HASH_A}_1`, "1"), user(`${HASH_A}_2`, "2")];
    const t3 = core.processTurn({ messages: rawTriple, state: makeChainState(), config: cfg, tokenCount: 200 });
    const projectedRaw = applyRemintBindings(rawTriple, t3.state);
    const projectedCloned = applyRemintBindings(structuredClone(projectedRaw) as CoreMessage[], t3.state);
    const processTurnCloned = core.processTurn({
      messages: structuredClone(projectedRaw) as CoreMessage[],
      state: t3.state,
      config: cfg,
      tokenCount: 200,
    }).resolvedOriginalMessages!;
    assert.deepEqual(t3.resolvedOriginalMessages!.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`]);
    assert.deepEqual(projectedRaw.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`]);
    assert.deepEqual(projectedCloned.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`]);
    assert.deepEqual(processTurnCloned.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`]);

    // 4. Raw pair [A, A_1] shifts identically to [A_1, A_2] in BOTH APIs, and
    //    project(raw) === project(clone(project(raw))) === processTurn(clone(project(raw))).
    const rawPair = [user(HASH_A, "0"), user(`${HASH_A}_1`, "1")];
    const projPair = applyRemintBindings(rawPair, makeChainState());
    assert.deepEqual(projPair.map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`]);
    assert.deepEqual(applyRemintBindings(structuredClone(projPair) as CoreMessage[], makeChainState()).map((m) => m.id), [`${HASH_A}_1`, `${HASH_A}_2`]);
    assert.deepEqual(
      core.processTurn({ messages: rawPair, state: makeChainState(), config: cfg, tokenCount: 200 }).resolvedOriginalMessages!.map((m) => m.id),
      [`${HASH_A}_1`, `${HASH_A}_2`],
      "processTurn must match applyRemintBindings on raw pair [A, A_1]",
    );
    assert.deepEqual(
      core.processTurn({ messages: structuredClone(projPair) as CoreMessage[], state: makeChainState(), config: cfg, tokenCount: 200 }).resolvedOriginalMessages!.map((m) => m.id),
      [`${HASH_A}_1`, `${HASH_A}_2`],
      "processTurn must match applyRemintBindings on cloned projected pair [A_1, A_2]",
    );
  });

  it("R5 P1-C: echoed prefix consumes prior quota so same-turn trailing multipart duplicate survives, and multi-occurrence inputs never oscillate across 4 turns + cold restart", () => {
    const core = createCore();
    const cfg = defaultConfig(100_000);

    // Counterexample 1: b1 = [A, A#p1, B, C], prior = [U, A, A#p1, B, C, X],
    // incoming = [U, A, A#p1, B, C, X, A, A#p1, D] -> trailing [A, A#p1] MUST mint [A_1, A_1#p1] and stay visible!
    const sEcho = createInitialState();
    const idD = "h_0000000000300004";
    const idX = "h_0000000000300005";
    sEcho.blocks.push(activeBlock("b1", [HASH_A, `${HASH_A}#p1`, HASH_B, HASH_C]));
    [USER0, HASH_A, `${HASH_A}#p1`, HASH_B, HASH_C, idX].forEach((id, i) => {
      const ref = `m${String(i + 1).padStart(5, "0")}`;
      sEcho.messageRefs.byRaw[id] = ref;
      sEcho.messageRefs.byRef[ref] = id;
    });
    sEcho.lastPassIds = [USER0, HASH_A, `${HASH_A}#p1`, HASH_B, HASH_C, idX];
    const echoIncoming: CoreMessage[] = [
      user(USER0, "u"),
      { id: HASH_A, role: "assistant", contentType: "text", text: "a-head" },
      { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "a-part" },
      user(HASH_B, "b"),
      { id: HASH_C, role: "assistant", contentType: "text", text: "c" },
      user(idX, "x"),
      { id: HASH_A, role: "assistant", contentType: "text", text: "a-head" },
      { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "a-part" },
      user(idD, "d"),
    ];
    const echoTurn = core.processTurn({ messages: echoIncoming, state: sEcho, config: cfg, tokenCount: 800 });
    assert.deepEqual(
      echoTurn.resolvedOriginalMessages!.map((m) => m.id),
      [USER0, HASH_A, `${HASH_A}#p1`, HASH_B, HASH_C, idX, `${HASH_A}_1`, `${HASH_A}_1#p1`, idD],
      "echoed prefix must consume prior quota so trailing new multipart copy mints [A_1, A_1#p1]",
    );
    assert.ok(echoTurn.messages.some((m) => m.id === `${HASH_A}_1`), "A_1 must remain visible on wire");
    assert.ok(echoTurn.messages.some((m) => m.id === `${HASH_A}_1#p1`), "A_1#p1 must remain visible on wire");

    // Counterexample 2a: repeated multipart [U, A, A#p1, A, A#p1, X] across 4 consecutive turns + cold restart.
    let sMulti = createInitialState();
    sMulti.blocks.push(activeBlock("b1", [HASH_A, `${HASH_A}#p1`]));
    sMulti.lastPassIds = [USER0, HASH_B];
    const multiInput: CoreMessage[] = [
      user(USER0, "u"),
      { id: HASH_A, role: "assistant", contentType: "text", text: "p1-head" },
      { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "p1-tail" },
      { id: HASH_A, role: "assistant", contentType: "text", text: "p2-head" },
      { id: `${HASH_A}#p1`, role: "assistant", contentType: "tool-call", text: "p2-tail" },
      user(HASH_B, "x"),
    ];
    const expectedMulti = [USER0, `${HASH_A}_1`, `${HASH_A}_1#p1`, `${HASH_A}_2`, `${HASH_A}_2#p1`, HASH_B];
    for (let turn = 1; turn <= 4; turn++) {
      const res = core.processTurn({ messages: multiInput, state: sMulti, config: cfg, tokenCount: 600 });
      assert.deepEqual(res.resolvedOriginalMessages!.map((m) => m.id), expectedMulti, `turn ${turn} must NOT oscillate`);
      assert.deepEqual(applyRemintBindings(multiInput, res.state).map((m) => m.id), expectedMulti, `turn ${turn} applyRemintBindings must match processTurn`);
      sMulti = res.state;
    }
    const coldMulti = { ...sMulti, lastPassIds: undefined };
    const afterColdMulti = core.processTurn({ messages: multiInput, state: coldMulti, config: cfg, tokenCount: 600 });
    assert.deepEqual(afterColdMulti.resolvedOriginalMessages!.map((m) => m.id), expectedMulti, "cold restart must preserve multi-occurrence ids without oscillation");

    // Counterexample 2b: triple bare [A, A, A] across 4 consecutive turns + cold restart.
    let sTriple = createInitialState();
    sTriple.blocks.push(activeBlock("b1", [HASH_A]));
    sTriple.lastPassIds = [USER0];
    const tripleInput: CoreMessage[] = [user(HASH_A, "0"), user(HASH_A, "1"), user(HASH_A, "2")];
    const expectedTriple = [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`];
    for (let turn = 1; turn <= 4; turn++) {
      const res = core.processTurn({ messages: tripleInput, state: sTriple, config: cfg, tokenCount: 400 });
      assert.deepEqual(res.resolvedOriginalMessages!.map((m) => m.id), expectedTriple, `[A,A,A] turn ${turn} must stay [A_1,A_2,A_3]`);
      assert.deepEqual(applyRemintBindings(tripleInput, res.state).map((m) => m.id), expectedTriple, `[A,A,A] turn ${turn} applyRemintBindings must match`);
      sTriple = res.state;
    }
    const afterColdTriple = core.processTurn({
      messages: tripleInput,
      state: { ...sTriple, lastPassIds: undefined },
      config: cfg,
      tokenCount: 400,
    });
    assert.deepEqual(afterColdTriple.resolvedOriginalMessages!.map((m) => m.id), expectedTriple, "[A,A,A] cold restart must stay [A_1,A_2,A_3]");
  });

  it("R5 P2-C: applyRemintBindings runs in linear O(N) time on a 4,000-link single-root chain", () => {
    const N = 4_000;
    const chainState = createInitialState();
    const bindings: Record<string, string> = {};
    const msgs: CoreMessage[] = [];
    for (let i = 0; i < N; i++) {
      const raw = i === 0 ? HASH_A : `${HASH_A}_${i}`;
      const target = `${HASH_A}_${i + 1}`;
      bindings[raw] = target;
      msgs.push(user(raw, `m-${i}`));
    }
    chainState.remintBindings = bindings;
    const t0 = performance.now();
    const out = applyRemintBindings(msgs, chainState);
    const elapsedMs = performance.now() - t0;
    assert.equal(out[0]!.id, `${HASH_A}_1`);
    assert.equal(out[N - 1]!.id, `${HASH_A}_${N}`);
    assert.ok(elapsedMs < 250, `4,000-link chain projection took ${elapsedMs.toFixed(1)}ms (expected O(N) < 250ms)`);
  });

  it("R6-05 / R6-06 / P1-3: asymmetric multipart occurrences, Cartesian product shapes, and cloned multi-target subsets match 1:1 between processTurn and applyRemintBindings", () => {
    const core = createCore();
    const cfg = defaultConfig(200_000);
    const makeParts = (base: string, shape: 0 | 1 | 2, label: string): CoreMessage[] => {
      const out: CoreMessage[] = [
        { id: base, role: "assistant", contentType: "text", text: `${label}-head` },
      ];
      if (shape >= 1) {
        out.push({ id: `${base}#p1`, role: "assistant", contentType: "tool-call", text: `${label}-p1` });
      }
      if (shape >= 2) {
        out.push({ id: `${base}#p2`, role: "assistant", contentType: "tool-call", text: `${label}-p2` });
      }
      return out;
    };

    // R6-05 + R6-06 + full 3x3 Cartesian product of {A, A+A#p1, A+A#p1+A#p2} x {A, A+A#p1, A+A#p1+A#p2}:
    for (const oldShape of [0, 1, 2] as const) {
      for (const newShape of [0, 1, 2] as const) {
        const st = createInitialState();
        const coveredIds = makeParts(HASH_A, Math.max(oldShape, 1) as 0 | 1 | 2, "cov").map((m) => m.id);
        st.blocks.push(activeBlock("b1", coveredIds));
        st.lastPassIds = [USER0, ...coveredIds, HASH_B];
        const inbound: CoreMessage[] = [
          user(USER0, "open"),
          ...makeParts(HASH_A, oldShape, "old"),
          user(HASH_B, "mid"),
          ...makeParts(HASH_A, newShape, "new"),
          user(HASH_C, "end"),
        ];
        const res = core.processTurn({ messages: inbound, state: st, config: cfg, tokenCount: 800 });
        const expectedNewIds = makeParts(`${HASH_A}_1`, newShape, "new").map((m) => m.id);
        const expectedResolved = [
          USER0,
          ...makeParts(HASH_A, oldShape, "old").map((m) => m.id),
          HASH_B,
          ...expectedNewIds,
          HASH_C,
        ];
        assert.deepEqual(
          res.resolvedOriginalMessages!.map((m) => m.id),
          expectedResolved,
          `shape (${oldShape} -> ${newShape}): processTurn must mint entire new occurrence and keep old occurrence bare`,
        );
        // R6-06: applyRemintBindings on raw inbound MUST agree 1:1 with processTurn!
        assert.deepEqual(
          applyRemintBindings(inbound, res.state).map((m) => m.id),
          expectedResolved,
          `shape (${oldShape} -> ${newShape}): applyRemintBindings must match processTurn 1:1`,
        );
        // New occurrence parts must ALL remain visible on wire after pruning b1!
        for (const id of expectedNewIds) {
          assert.ok(
            res.messages.some((m) => m.id === id),
            `shape (${oldShape} -> ${newShape}): new part ${id} must remain visible on wire`,
          );
        }
      }
    }

    // P1-3C: cloned multi-binding target mixed with bare occurrences `[U, A_2, A, A, X]`
    // under `A -> [A_1, A_2, A_3]` keeps `A_2` seated (never shifts to `A_4`) and agrees
    // 1:1 between `applyRemintBindings` and `processTurn`!
    const multiState = createInitialState();
    multiState.blocks.push(activeBlock("b1", [HASH_A]));
    multiState.remintBindings = { [HASH_A]: `${HASH_A}_1` };
    multiState.remintMultiBindings = {
      [HASH_A]: [`${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`],
    };
    multiState.remintProvenance = { [HASH_A]: `v:${HASH_A}_1` };
    multiState.lastPassIds = [USER0, `${HASH_A}_1`, `${HASH_A}_2`, `${HASH_A}_3`, HASH_B];
    const clonedMixed: CoreMessage[] = structuredClone([
      user(USER0, "u"),
      user(`${HASH_A}_2`, "already-second"),
      user(HASH_A, "bare-first"),
      user(HASH_A, "bare-second"),
      user(HASH_B, "x"),
    ]);
    const expectedMixed = [USER0, `${HASH_A}_2`, `${HASH_A}_1`, `${HASH_A}_3`, HASH_B];
    assert.deepEqual(
      applyRemintBindings(clonedMixed, multiState).map((m) => m.id),
      expectedMixed,
      "applyRemintBindings must keep cloned A_2 seated and assign [A_1, A_3] to bare copies",
    );
    const turnedMixed = core.processTurn({
      messages: structuredClone(clonedMixed),
      state: multiState,
      config: cfg,
      tokenCount: 800,
    });
    assert.deepEqual(
      turnedMixed.resolvedOriginalMessages!.map((m) => m.id),
      expectedMixed,
      "processTurn must keep cloned A_2 seated (no drift to A_4) and match applyRemintBindings",
    );
    assert.deepEqual(
      applyRemintBindings(structuredClone(clonedMixed), turnedMixed.state).map((m) => m.id),
      expectedMixed,
      "applyRemintBindings with post-turn state must stay 1:1 identical",
    );
  });
});
