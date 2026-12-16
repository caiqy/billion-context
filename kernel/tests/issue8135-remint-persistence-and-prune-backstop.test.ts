import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { createCore } from "../src/compress.js";
import { createInitialState } from "../src/state.js";
import { defaultConfig } from "../src/config.js";
import { prune } from "../src/prune.js";
import { applyRemintBindings, remintCoveredLiveIdsWithBindings } from "../src/instance-reid.js";
import { collectBlockContent } from "../src/decompress.js";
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
  });
});
