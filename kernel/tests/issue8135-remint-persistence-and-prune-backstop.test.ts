import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createCore } from "../src/compress.js";
import { createInitialState } from "../src/state.js";
import { defaultConfig } from "../src/config.js";
import { prune } from "../src/prune.js";
import { applyRemintBindings } from "../src/instance-reid.js";
import { buildStatusReport } from "../src/report.js";
import { coreToGoogle } from "../src/wire/google.js";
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
});
