import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, ToolResultMessage, UserMessage } from "@earendil-works/pi-ai";
import { historyItemKeyResolver, MessageCostCache } from "../src/context-costs.ts";
import { ContextUsageTracker } from "../src/context-usage.ts";
import type { HistoryItem } from "../src/history.ts";

const timestamp = 1;
const entryTimestamp = "2026-11-09T00:00:00.000Z";

const assistant = (callIds: string[]): AssistantMessage => ({ role: "assistant", timestamp,
	content: callIds.map((id) => ({ type: "toolCall", id, name: "read", arguments: { path: `${id}.txt` } })),
	api: "test", provider: "p", model: "m",
	usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
	stopReason: "toolUse" });

const result = (callId: string): ToolResultMessage => ({ role: "toolResult", toolCallId: callId, toolName: "read",
	timestamp, isError: false, content: [{ type: "text", text: `${callId} output` }] });

const modelTurn = (id: string, callIds: string[]): HistoryItem => {
	const assistantMessage = assistant(callIds);
	return { id, kind: "modelTurn", sequence: 1, timestamp: entryTimestamp, assistantMessage,
		toolResults: callIds.map((callId) => result(callId)),
		metadata: { tools: ["read"], files: [], failed: false } };
};

test("keyed costs are computed once per key even for fresh message objects", () => {
	const cache = new MessageCostCache();
	let fingerprints = 0;
	let estimates = 0;
	const messageA = result("call-1");
	const messageB = result("call-1");
	assert.equal(cache.fingerprint(messageA, "turn-1#call-1", () => { fingerprints++; return "fp"; }), "fp");
	assert.equal(cache.fingerprint(messageB, "turn-1#call-1", () => { fingerprints++; return "fp"; }), "fp");
	assert.equal(fingerprints, 1);
	assert.equal(cache.estimate(messageA, "turn-1#call-1", () => { estimates++; return 7; }), 7);
	assert.equal(cache.estimate(messageB, "turn-1#call-1", () => { estimates++; return 7; }), 7);
	assert.equal(estimates, 1);
	// A cleared cache recomputes under the same key.
	cache.clear();
	assert.equal(cache.estimate(messageB, "turn-1#call-1", () => { estimates++; return 7; }), 7);
	assert.equal(estimates, 2);
});

test("keyless messages fall back to object identity", () => {
	const cache = new MessageCostCache();
	const message = result("call-1");
	let computes = 0;
	const compute = () => { computes++; return "fp"; };
	assert.equal(cache.fingerprint(message, undefined, compute), "fp");
	assert.equal(cache.fingerprint(message, undefined, compute), "fp");
	assert.equal(computes, 1);
	const rebuilt = result("call-1");
	assert.equal(cache.fingerprint(rebuilt, undefined, compute), "fp");
	assert.equal(computes, 2);
});

test("the resolver binds assistant and tool-result messages to entry-derived keys", () => {
	const items: HistoryItem[] = [
		{ id: "user-1", kind: "user", sequence: 0, timestamp: entryTimestamp, userMessage: { role: "user", content: "request", timestamp } },
		modelTurn("turn-1", ["call-1a", "call-1b"]),
	];
	const keyFor = historyItemKeyResolver(items);
	assert.equal(keyFor(items[1]!.kind === "modelTurn" ? items[1]!.assistantMessage : assistant([])), "turn-1");
	assert.equal(keyFor(result("call-1a")), "turn-1#call-1a");
	assert.equal(keyFor(result("call-1b")), "turn-1#call-1b");
	assert.equal(keyFor(items[0]!.kind === "user" ? items[0]!.userMessage : result("x")), undefined);
	assert.equal(keyFor(assistant(["call-unknown"])), undefined);
});

test("a message rewritten under a journal key gets its own costs and leaves the journal's intact", () => {
	const cache = new MessageCostCache();
	const journal = result("call-1");
	const rewritten: ToolResultMessage = { ...result("call-1"), content: [{ type: "text", text: "short replacement" }] };
	let estimates = 0;
	const estimate = (value: number) => () => { estimates++; return value; };
	assert.equal(cache.estimate(journal, "turn-1#call-1", estimate(100_000)), 100_000);
	assert.equal(cache.estimate(rewritten, "turn-1#call-1", estimate(15)), 15);
	assert.equal(estimates, 2);
	// A fresh clone of the journal message still reuses the keyed cost.
	assert.equal(cache.estimate(structuredClone(journal), "turn-1#call-1", estimate(-1)), 100_000);
	assert.equal(estimates, 2);
});

test("a recovered tool result is not treated as its persistent original", () => {
	const turn = modelTurn("turn-1", ["call-1"]);
	assert.equal(turn.kind, "modelTurn");
	if (turn.kind !== "modelTurn") return;
	turn.toolResults[0] = { ...turn.toolResults[0]!, content: [{ type: "text", text: "x".repeat(400_000) }] };
	const persistent = [structuredClone(turn.assistantMessage), structuredClone(turn.toolResults[0]!)];
	const tracker = new ContextUsageTracker(new MessageCostCache());
	tracker.bindKeys(historyItemKeyResolver([turn]));

	// Pi clones messages for every context hook; the original still matches its journal entry.
	assert.deepEqual(tracker.outgoingOnly(structuredClone(persistent), persistent), [false, false]);
	const recovered: ToolResultMessage = { ...structuredClone(turn.toolResults[0]!),
		content: [{ type: "text", text: "Read the exact stored result with read_context_output(...)." }] };
	assert.deepEqual(tracker.outgoingOnly([structuredClone(persistent[0]!), recovered], persistent), [false, true]);
});

test("a rewritten assistant counts as saved only through a unique saved match", () => {
	const tracker = new ContextUsageTracker(new MessageCostCache());
	const saved = [assistant(["call-1"]), result("call-1")];
	const rewritten = (message: AssistantMessage, extra: object): AssistantMessage => ({ ...structuredClone(message), ...extra });

	// An earlier context handler rewrote the saved assistant; its timestamp and call IDs still match.
	const relabelled = rewritten(saved[0] as AssistantMessage, { model: "relabelled" });
	assert.deepEqual(tracker.outgoingOnly([relabelled, structuredClone(saved[1]!)], saved), [false, false]);

	// An outgoing exchange that reuses the saved call ID is not the saved message.
	const reused = rewritten(saved[0] as AssistantMessage, { timestamp: timestamp + 1, model: "outgoing" });
	assert.deepEqual(tracker.outgoingOnly([structuredClone(saved[0]!), structuredClone(saved[1]!), reused], saved),
		[false, false, true]);
	// Without an exact copy, only the timestamp tells the reused call ID apart from the saved one.
	assert.deepEqual(tracker.outgoingOnly([reused, structuredClone(saved[1]!)], saved), [true, false]);

	// A rewrite whose saved position is out of order with the exact matches stays outgoing-only.
	const savedPair = [...saved, assistant(["call-2"]), result("call-2")].map((message, index) =>
		({ ...message, timestamp: timestamp + index }) as AssistantMessage | ToolResultMessage);
	const movedFirst = rewritten(savedPair[0] as AssistantMessage, { model: "moved" });
	assert.deepEqual(tracker.outgoingOnly(
		[structuredClone(savedPair[2]!), structuredClone(savedPair[3]!), movedFirst, structuredClone(savedPair[1]!)], savedPair),
	[false, false, true, true]);
	assert.deepEqual(tracker.outgoingOnly(
		[movedFirst, structuredClone(savedPair[1]!), structuredClone(savedPair[2]!), structuredClone(savedPair[3]!)], savedPair),
	[false, false, false, false]);
	// A rewrite moved ahead of earlier exact matches stays outgoing-only.
	const movedLater = rewritten(savedPair[2] as AssistantMessage, { model: "moved" });
	assert.deepEqual(tracker.outgoingOnly(
		[movedLater, structuredClone(savedPair[0]!), structuredClone(savedPair[1]!), structuredClone(savedPair[3]!)], savedPair),
	[true, false, false, false]);

	// Two candidates for one saved assistant are ambiguous, so neither inherits its provenance.
	const twin = rewritten(saved[0] as AssistantMessage, { model: "twin" });
	assert.deepEqual(tracker.outgoingOnly([relabelled, twin], saved), [true, true]);
	assert.deepEqual(tracker.outgoingOnly([structuredClone(saved[0]!), twin], saved), [false, true]);
});
