import assert from "node:assert/strict";
import { mkdtemp, mkdir, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import {
	buildSessionProjection, convertToLlm, estimateTokens,
	type RegisteredCommand, type SessionBeforeForkEvent, type SessionBeforeSwitchEvent, type SessionBeforeTreeEvent,
} from "@earendil-works/pi-coding-agent";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import { clampMaxTokensToContext } from "@earendil-works/pi-ai/api/simple-options";
import { estimateContextTokens } from "@earendil-works/pi-ai/utils/estimate";
import { ContextCutState } from "../src/context-cut.ts";
import { ContextUsageTracker } from "../src/context-usage.ts";
import { fixtureFromEntries, pagingFixture, type PagingFixture } from "./fixtures/context-cut.ts";
import contextPagingExtension, { resolveContextPagingSettings } from "../src/index.ts";
import { HistoryNavigator } from "../src/navigator.ts";

type Handler = (event: any, ctx: any) => unknown;

type Settings = {
	globalSettings: unknown;
	projectSettings?: unknown;
	projectTrusted: boolean;
};

const user = (content: string) => ({ role: "user" as const, content, timestamp: 0 });
const custom = (content: string) => ({
	role: "custom" as const,
	customType: "test-request",
	content,
	display: true,
	timestamp: 0,
});
const assistant = (text: string, usage?: object, stopReason = "stop") => ({
	role: "assistant" as const,
	content: [{ type: "text" as const, text }],
	timestamp: 0,
	usage,
	stopReason,
});
const toolAssistant = (id: string, name = "read") => ({
	role: "assistant" as const,
	content: [{ type: "toolCall" as const, id, name, arguments: { path: "src/file.ts" } }],
	timestamp: 0,
});
const result = (toolCallId: string, text: string) => ({
	role: "toolResult" as const,
	toolCallId,
	toolName: "read",
	content: [{ type: "text" as const, text }],
	isError: false,
	timestamp: 0,
});
const at = <T extends object>(message: T, timestamp: number) => ({ ...message, timestamp });
/** What a message adds to the provider request, as Pi's reply cap counts it. */
const sentCost = (messages: readonly object[]) =>
	convertToLlm(messages as any).reduce((total, message) => total + estimateTokens(message), 0);
const entry = (id: string, message: object) => ({
	id,
	type: "message" as const,
	timestamp: "2026-09-21T00:00:00.000Z",
	message,
});
const branchFor = (reason: string) => [entry(`user-${reason}`, user(reason))];
const marker = (message: any) => typeof message.content === "string"
	? message.content
	: message.content?.map((block: any) => block.text ?? "").join("") ?? "";
const isPagingNotice = (message: object) => marker(message).startsWith("[Context paging notice");
// Retention checks ignore the generated notice, which may quote evicted conversation.
const hasMarker = (messages: readonly object[], value: string) => messages.some((message) => !isPagingNotice(message) && marker(message).includes(value));
const hasNotice = (messages: readonly object[]) => messages.some(isPagingNotice);
const statusTokens = (usage: number, suffix: readonly object[]) =>
	usage + suffix.reduce((sum, message) => sum + estimateTokens(message as any), 0);

function createHarness(settings: Settings | null = { globalSettings: {}, projectTrusted: false }) {
	const handlers = new Map<string, Handler>();
	const commands = new Map<string, Omit<RegisteredCommand, "name" | "sourceInfo">>();
	const tools: any[] = [];
	const notifications: Array<{ message: string; level: string }> = [];
	let branch: any[] = branchFor("initial");
	let branchReads = 0;
	let branchError: Error | undefined;
	let projectedMessages: object[] | undefined;
	let aborts = 0;
	let appends = 0;
	let contextUsage: unknown;
	let activeTools = ["small", "missing"];
	const listeners = new Map<string, Array<(data: unknown) => void>>();
	const models: Array<{ provider: string; id: string; contextWindow: number }> = [];
	const pi = {
		on(name: string, handler: Handler) { handlers.set(name, handler); },
		events: {
			on(channel: string, listener: (data: unknown) => void) {
				listeners.set(channel, [...listeners.get(channel) ?? [], listener]);
				return () => {};
			},
			emit(channel: string, data: unknown) { for (const listener of listeners.get(channel) ?? []) listener(data); },
		},
		registerCommand(name: string, command: Omit<RegisteredCommand, "name" | "sourceInfo">) { commands.set(name, command); },
		registerTool(tool: any) { tools.push(tool); },
		appendEntry(customType: string, data: unknown) {
			appends++;
			branch = [...branch, { type: "custom", id: `custom-${appends}`, customType, data }];
		},
		getActiveTools: () => activeTools,
		getAllTools: () => [
			{ name: "small", description: "small active tool", parameters: { type: "object" } },
			{ name: "large-inactive", description: "x".repeat(300_000), parameters: { type: "object" } },
		],
	};
	const ctx = {
		sessionManager: {
			getBranch: () => {
				branchReads++;
				if (branchError) throw branchError;
				return branch;
			},
			buildSessionProjection: () => ({
				messages: projectedMessages ?? branch.flatMap((item: any) =>
					item.type === "custom_message" ? buildSessionProjection([item]).messages
						: item.type === "message" ? [item.message] : []),
			}),
		},
		getSystemPrompt: () => "system",
		getContextUsage: () => contextUsage,
		isProjectTrusted: () => false,
		model: { contextWindow: 64_000 } as { contextWindow: number; api?: string; provider?: string; id?: string },
		modelRegistry: { find: (provider: string, id: string) => models.find((model) => model.provider === provider && model.id === id) },
		ui: { notify: (message: string, level: string) => notifications.push({ message, level }) },
		abort: () => { aborts++; },
	};
	contextPagingExtension(pi as any, settings ?? undefined);
	return {
		events: pi.events,
		handlers,
		commands,
		tools,
		ctx,
		notifications,
		branch: () => branch,
		setBranch: (next: any[]) => { branch = next; branchError = undefined; },
		setBranchError: (error: Error) => { branchError = error; },
		setProjectedMessages: (next: object[] | undefined) => { projectedMessages = next; },
		branchReads: () => branchReads,
		resetBranchReads: () => { branchReads = 0; },
		abortCalls: () => aborts,
		appendCalls: () => appends,
		setContextUsage: (next: unknown) => { contextUsage = next; },
		setActiveTools: (next: string[]) => { activeTools = next; },
		addModel: (model: { provider: string; id: string; contextWindow: number }) => { models.push(model); },
		emitEvent: (channel: string, data: unknown) => pi.events.emit(channel, data),
	};
}

async function emit(harness: ReturnType<typeof createHarness>, name: string, event: any) {
	return await harness.handlers.get(name)?.(event, harness.ctx);
}

async function runPagingCommand(harness: ReturnType<typeof createHarness>, args: string) {
	const command = harness.commands.get("context-paging");
	assert.ok(command, "the context-paging command must be registered");
	await command.handler(args, harness.ctx as any);
}

async function searchIds(harness: ReturnType<typeof createHarness>, query: string) {
	const search = harness.tools.find((tool) => tool.name === "search_history");
	const response = await search.execute("call", { query }, undefined, undefined, harness.ctx);
	return JSON.parse(response.content[0].text).references.map((reference: { historyId: string }) => reference.historyId);
}

test("resolves enabled setting precedence", () => {
	assert.equal(resolveContextPagingSettings({
		globalSettings: {},
		projectTrusted: false,
	}).enabled, true);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { enabled: false } },
		projectTrusted: false,
	}).enabled, false);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { enabled: false } },
		projectSettings: { contextPaging: { enabled: true } },
		projectTrusted: true,
	}).enabled, true);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { enabled: false } },
		projectSettings: { contextPaging: { enabled: true } },
		projectTrusted: false,
	}).enabled, false);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { enabled: true } },
		projectSettings: { contextPaging: { enabled: "yes" } },
		projectTrusted: true,
	}).enabled, true);
});

test("resolves valid token budgets by trusted source precedence", () => {
	assert.equal(resolveContextPagingSettings({
		globalSettings: {},
		projectTrusted: false,
	}).tokenBudget, 128_000);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { tokenBudget: 96_000 } },
		projectTrusted: false,
	}).tokenBudget, 96_000);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { tokenBudget: 96_000 } },
		projectSettings: { contextPaging: { tokenBudget: 72_000 } },
		projectTrusted: true,
	}).tokenBudget, 72_000);
	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { tokenBudget: 96_000 } },
		projectSettings: { contextPaging: { tokenBudget: 72_000 } },
		projectTrusted: false,
	}).tokenBudget, 96_000);
});

test("falls through invalid token budgets without throwing", () => {
	for (const tokenBudget of [
		0,
		-1,
		1.5,
		"128000",
		[],
		{},
		Number.NaN,
		Number.POSITIVE_INFINITY,
		Number.MAX_SAFE_INTEGER + 1,
	]) {
		assert.equal(resolveContextPagingSettings({
			globalSettings: { contextPaging: { tokenBudget } },
			projectTrusted: false,
		}).tokenBudget, 128_000);
	}

	assert.equal(resolveContextPagingSettings({
		globalSettings: { contextPaging: { tokenBudget: 96_000 } },
		projectSettings: { contextPaging: { tokenBudget: "invalid" } },
		projectTrusted: true,
	}).tokenBudget, 96_000);
});

test("uses the resolved lower trim target when stable cuts are committed", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { tokenBudget: 128_000, trimToTokens: 80_000 } }, projectTrusted: false,
	});
	harness.ctx.model.contextWindow = 128_000;
	const completed = ["LEGACY_A", "LEGACY_B", "LEGACY_C"].flatMap((label) => [
		user(`${label}_REQUEST ${"x".repeat(120_000)}`),
		assistant(`${label}_ANSWER ${"x".repeat(120_000)}`),
	]);
	const messages = [...completed, user("ACTIVE_REQUEST")];
	harness.setBranch(messages.map((message, index) => entry(`legacy-${index}`, message)));
	const selection = await emit(harness, "context", { type: "context", messages }) as { messages: object[] };

	assert.equal(hasMarker(selection.messages, "LEGACY_A"), false);
	assert.equal(hasMarker(selection.messages, "LEGACY_B"), false);
	assert.equal(hasMarker(selection.messages, "LEGACY_C"), true);
	assert.equal(hasMarker(selection.messages, "ACTIVE_REQUEST"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("registers only paging lifecycle handlers", () => {
	const harness = createHarness();
	assert.equal(harness.tools.length, 4);
	assert.deepEqual([...harness.handlers.keys()].sort(), [
		"agent_end",
		"context",
		"context_with_system",
		"message_end",
		"model_select",
		"session_before_compact",
		"session_compact",
		"session_shutdown",
		"session_start",
		"session_tree",
		"turn_end",
		"turn_start",
	]);
	assert.equal(harness.handlers.has("session_before_tree"), false);
});

test("refreshes navigation history for session lifecycle changes without cancelling tree navigation", async () => {
	const harness = createHarness();
	for (const reason of ["startup", "new", "resume", "fork", "reload"] as const) {
		harness.setBranch(branchFor(reason));
		harness.resetBranchReads();
		await emit(harness, "session_start", { reason });
		assert.equal(harness.branchReads(), 1);
		assert.deepEqual(await searchIds(harness, reason), [`user-${reason}`]);
	}

	harness.setBranch(branchFor("turn-end"));
	harness.resetBranchReads();
	await emit(harness, "turn_end", {});
	assert.equal(harness.branchReads(), 1);
	assert.deepEqual(await searchIds(harness, "turn-end"), ["user-turn-end"]);

	harness.setBranch(branchFor("old-tree"));
	harness.resetBranchReads();
	await emit(harness, "session_start", { reason: "startup" });
	assert.equal(harness.branchReads(), 1);
	assert.deepEqual(await searchIds(harness, "old-tree"), ["user-old-tree"]);
	harness.setBranch(branchFor("tree"));
	harness.resetBranchReads();
	assert.equal(await emit(harness, "session_tree", {}), undefined);
	assert.equal(harness.branchReads(), 1);
	assert.deepEqual(await searchIds(harness, "old-tree"), []);
	assert.deepEqual(await searchIds(harness, "tree"), ["user-tree"]);

	harness.setBranchError(new Error("LIFECYCLE_PROJECTION_FAILURE"));
	harness.resetBranchReads();
	await emit(harness, "turn_end", {});
	assert.equal(harness.branchReads(), 1);
	assert.match(harness.notifications.at(-1)?.message ?? "", /LIFECYCLE_PROJECTION_FAILURE/);
	harness.setBranch(branchFor("after-failure"));
	const canonicalMessages = [user("CANONICAL_AFTER_LIFECYCLE_FAILURE")];
	assert.deepEqual(await emit(harness, "context", { messages: canonicalMessages }), {
		messages: canonicalMessages,
	});
	assert.equal(harness.abortCalls(), 0);
});

test("keeps interrupted exchanges in raw lifecycle history while omitting them from provider context", async () => {
	const harness = createHarness();
	const failed = { ...toolAssistant("failed-call"), stopReason: "aborted" as const };
	const rawBranch = [
		entry("failed-turn", failed),
		entry("next-user", user("continue after interruption")),
	];
	const rawBefore = structuredClone(rawBranch);
	for (const reason of ["startup", "resume"] as const) {
		harness.setBranch(rawBranch);
		await emit(harness, "session_start", { reason });
		assert.deepEqual(harness.branch(), rawBefore);
	}
	harness.setBranch(rawBranch);
	await emit(harness, "session_tree", {});
	assert.deepEqual(harness.branch(), rawBefore);

	const canonical = [failed, user("continue after interruption")];
	const selection = await emit(harness, "context", { messages: canonical }) as any;
	assert.deepEqual(selection.messages, [canonical[1]]);
	assert.equal(harness.abortCalls(), 0);
	assert.equal(harness.appendCalls(), 0);
	assert.deepEqual(harness.branch(), rawBefore);
});

test("selects canonical context and isolates raw-history failures", async () => {
	const harness = createHarness();
	const canonicalMessages = [user("CANONICAL_ONLY")];
	harness.setBranch([entry("raw", user("RAW_ONLY"))]);
	const canonical = await emit(harness, "context", { messages: canonicalMessages });
	assert.equal(hasMarker((canonical as any).messages, "CANONICAL_ONLY"), true);
	assert.equal(hasMarker((canonical as any).messages, "RAW_ONLY"), false);
	assert.deepEqual(canonical, { messages: canonicalMessages });
	assert.equal((canonical as any).messages, canonicalMessages);
	assert.equal((canonical as any).messages[0], canonicalMessages[0]);

	harness.setBranch([entry("orphan", result("missing", "ORPHAN_TOOL_RESULT"))]);
	assert.deepEqual(await emit(harness, "context", { messages: canonicalMessages }), {
		messages: canonicalMessages,
	});
	assert.equal(harness.abortCalls(), 0);
	assert.match(harness.notifications.at(-1)?.message ?? "", /ORPHAN_TOOL_RESULT/);

	const malformed = [result("orphan", "bad")];
	const malformedResult = await emit(harness, "context", { messages: malformed }) as any;
	assert.deepEqual(malformedResult, { messages: malformed });
	assert.equal(malformedResult.messages, malformed);
	assert.equal(malformedResult.messages[0], malformed[0]);
	assert.equal(harness.abortCalls(), 1);
	assert.match(harness.notifications.at(-1)?.message ?? "", /aborted this provider call/i);
});

test("sends a session compacted during a tool call and keeps the boundary result recoverable", async () => {
	const harness = createHarness();
	const summary = { role: "compactionSummary", summary: "HANDOFF_SUMMARY", tokensBefore: 1_000, timestamp: 0 };
	const boundaryResult = result("handoff-call", "HANDOFF_RESULT");
	const next = user("next request");
	harness.setBranch([
		entry("user-1", user("start handoff")),
		entry("assistant-1", toolAssistant("handoff-call", "handoff")),
		{ id: "compaction-1", type: "compaction", summary: "HANDOFF_SUMMARY", firstKeptEntryId: "compaction-1", tokensBefore: 1_000, timestamp: "2026-09-21T00:00:00.000Z" },
		entry("result-1", boundaryResult),
		entry("user-2", next),
	]);
	await emit(harness, "session_start", { reason: "reload" });

	const selection = await emit(harness, "context", { messages: [summary, boundaryResult, next] }) as any;
	assert.equal(harness.abortCalls(), 0);
	assert.deepEqual(selection.messages, [summary, next]);

	assert.deepEqual(await searchIds(harness, "HANDOFF_RESULT"), ["assistant-1"]);
	const load = harness.tools.find((tool) => tool.name === "load_history");
	const loaded = await load.execute("call", { historyIds: ["assistant-1"] }, undefined, undefined, harness.ctx);
	assert.match(loaded.content.map((block: any) => block.text).join(""), /HANDOFF_RESULT/);
});

test("uses a tracked measured anchor when raw history returns after paging", async (t) => {
	const prepares = t.mock.method(ContextUsageTracker.prototype, "prepare");
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 64_000, trimToTokens: 64_000 } },
		projectTrusted: false,
	});
	const old = user(`OLD_RAW_HISTORY ${"x".repeat(300_000)}`);
	const active = user("ACTIVE_REQUEST");
	const first = await emit(harness, "context", { messages: [old, active] }) as any;
	assert.equal(hasMarker(first.messages, "OLD_RAW_HISTORY"), false);

	const response = assistant("MODEL_RESPONSE", { totalTokens: 50_000 });
	const next = user("NEXT_REQUEST");
	harness.setBranch([entry("old", old), entry("active", active), entry("response", response), entry("next", next)]);
	await emit(harness, "turn_end", { message: response });
	harness.setContextUsage({ tokens: statusTokens(50_000, [next]), contextWindow: 64_000, percent: 78 });
	const second = await emit(harness, "context", { messages: [old, active, response, next] }) as any;

	assert.equal(typeof prepares.mock.calls.at(-1)?.result, "number", "the real tracker supplies measured accounting");
	assert.equal(hasMarker(second.messages, "OLD_RAW_HISTORY"), false);
	assert.equal(hasMarker(second.messages, "ACTIVE_REQUEST"), true);
	assert.equal(hasMarker(second.messages, "NEXT_REQUEST"), true);
});

test("evicts consumed recovery through the extension without a false provider abort", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 400 } }, projectTrusted: false,
	});
	const request = user("ACTIVE_RECOVERY_REQUEST");
	harness.setBranch([entry("request", request)]);
	await emit(harness, "context", { messages: [request] });
	const warmup = { ...toolAssistant("warmup"), usage: { totalTokens: 90 } };
	const warmupResult = result("warmup", "small result");
	harness.setBranch([...harness.branch(), entry("warmup", warmup), entry("warmup-result", warmupResult)]);
	await emit(harness, "turn_end", { message: warmup });

	const load = toolAssistant("recovery");
	const payload = result("recovery", "RECOVERY_PAYLOAD " + "x".repeat(3_000));
	harness.setBranch([...harness.branch(), entry("load", load), entry("payload", payload)]);
	harness.setContextUsage({ tokens: statusTokens(90, [warmupResult, load, payload]) });
	const unread = await emit(harness, "context", { messages: harness.branch().map((item) => item.message) }) as any;
	assert.equal(hasMarker(unread.messages, "RECOVERY_PAYLOAD"), true, "newest unread recovery remains protected");

	const response = { ...toolAssistant("continuation"), usage: { totalTokens: 1_500 } };
	const newest = result("continuation", "NEWEST_RESULT");
	harness.setBranch([...harness.branch(), entry("response", response), entry("newest", newest)]);
	await emit(harness, "turn_end", { message: response });
	harness.setContextUsage({ tokens: statusTokens(1_500, [newest]) });
	const stored = JSON.stringify(harness.branch());
	const selected = await emit(harness, "context", { messages: harness.branch().map((item) => item.message) }) as any;
	assert.equal(harness.abortCalls(), 0);
	assert.equal(hasMarker(selected.messages, "RECOVERY_PAYLOAD"), false);
	assert.equal(hasMarker(selected.messages, "ACTIVE_RECOVERY_REQUEST"), true);
	assert.equal(hasMarker(selected.messages, "NEWEST_RESULT"), true);
	assert.equal(JSON.stringify(harness.branch()), stored);
});

test("keeps persistent requests, outgoing instructions, and protected tool continuations", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 300 } },
		projectTrusted: false,
	});
	const old = user(`OLD ${"x".repeat(2_000)}`);
	const actual = user(`ACTUAL ${"x".repeat(800)}`);
	const call = toolAssistant("protected-call");
	const toolResult = result("protected-call", `PROTECTED_RESULT ${"x".repeat(800)}`);
	const injected = user("outgoing extension instruction");
	harness.setBranch([
		entry("old", old),
		entry("actual", actual),
		entry("call", call),
		entry("result", toolResult),
	]);
	const selection = await emit(harness, "context", { messages: [old, actual, call, toolResult, injected] }) as any;

	assert.equal(hasMarker(selection.messages, "OLD"), false);
	assert.equal(hasMarker(selection.messages, "ACTUAL"), true);
	assert.equal(hasMarker(selection.messages, "PROTECTED_RESULT"), true);
	assert.equal(hasMarker(selection.messages, "outgoing extension instruction"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("keeps an active tool exchange whose saved assistant was rewritten by an earlier context handler", async () => {
	const harness = createHarness();
	const request = user("ACTIVE_REQUEST");
	const thinkingCall = (thinking: string) => ({
		role: "assistant" as const,
		content: [
			{ type: "thinking" as const, thinking, thinkingSignature: "{\"id\":\"rs_1\"}" },
			{ type: "toolCall" as const, id: "relabelled-call", name: "read", arguments: { path: "src/file.ts" } },
		],
		timestamp: 0,
	});
	// pi-tool-display saves a display label in thinking text and strips it before each model call.
	const saved = thinkingCall("\u001b[38;2;167;152;215mThinking:\u001b[39m **Reading the file**");
	const outgoing = thinkingCall("**Reading the file**");
	const toolResult = result("relabelled-call", "RELABELLED_RESULT");
	harness.setBranch([entry("request", request), entry("call", saved), entry("result", toolResult)]);

	const selection = await emit(harness, "context", { messages: [request, outgoing, toolResult] }) as any;

	assert.equal(harness.abortCalls(), 0, harness.notifications.map(({ message }) => message).join("\n"));
	assert.deepEqual(selection.messages, [request, outgoing, toolResult]);
});

test("a rewritten tool call moved out of saved order does not displace the newest unread result", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 800 } },
		projectTrusted: false,
	});
	const request = user("ACTIVE_REQUEST");
	const thinkingCall = (id: string, thinking: string, timestamp: number) => ({
		role: "assistant" as const,
		content: [
			{ type: "thinking" as const, thinking, thinkingSignature: `{"id":"rs_${id}"}` },
			{ type: "toolCall" as const, id, name: "read", arguments: { path: `${id}.ts` } },
		],
		timestamp,
	});
	const label = "\u001b[38;2;167;152;215mThinking:\u001b[39m ";
	const older = thinkingCall("older-call", `${label}**Older**`, 1);
	const olderResult = result("older-call", `OLDER_RESULT ${"x".repeat(1_600)}`);
	const newest = thinkingCall("newest-call", `${label}**Newest**`, 2);
	const newestResult = result("newest-call", `NEWEST_RESULT ${"x".repeat(1_600)}`);
	harness.setBranch([
		entry("request", request), entry("older", older), entry("older-result", olderResult),
		entry("newest", newest), entry("newest-result", newestResult),
	]);
	// An earlier handler strips the older label and moves that exchange after the newest one.
	const movedOlder = thinkingCall("older-call", "**Older**", 1);

	const selection = await emit(harness, "context", {
		messages: [request, newest, newestResult, movedOlder, olderResult],
	}) as any;

	assert.equal(harness.abortCalls(), 0, harness.notifications.map(({ message }) => message).join("\n"));
	assert.equal(hasMarker(selection.messages, "NEWEST_RESULT"), true, "the newest unread result reaches the model");
});

test("replaying a cut after turn completion keeps a rewritten call and its replaced result together", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 1_200, trimToTokens: 450 } },
		projectTrusted: false,
	});
	const at = (message: object, timestamp: number) => ({ ...message, timestamp });
	const call = (id: string) => ({ type: "toolCall" as const, id, name: "read", arguments: { path: `${id}.ts` } });
	const thinkingCall = (thinking: string) => ({ role: "assistant" as const, content: [{ type: "thinking" as const, thinking }, call("call-a")], timestamp: 4 });
	const journal = [
		at(user(`OLD_REQUEST ${"x".repeat(3_200)}`), 1), at(assistant("OLD_REPLY"), 2), at(user("ACTIVE_REQUEST"), 3),
		thinkingCall("Thinking: reading A"), at(result("call-a", "ORIGINAL_A"), 5),
		{ role: "assistant" as const, content: [call("call-b")], timestamp: 6 }, at(result("call-b", `RESULT_B ${"b".repeat(1_000)}`), 7),
	];
	// An earlier handler strips the thinking label, and the result A sent to the model differs from the saved one.
	const outgoing = [...journal];
	outgoing[3] = thinkingCall("reading A");
	outgoing[4] = at(result("call-a", `REPLACEMENT_A ${"a".repeat(1_400)}`), 5);
	const tail = [at(assistant("COMPLETED_REPLY"), 8), at(user("NEXT_REQUEST"), 9)];
	const hasCallA = (messages: any[]) => messages.some((message) => message.role === "assistant"
		&& message.content.some((block: any) => block.type === "toolCall" && block.id === "call-a"));
	const hasResultA = (messages: any[]) => messages.some((message) => message.role === "toolResult" && message.toolCallId === "call-a");

	harness.setBranch(journal.map((message, index) => entry(`entry-${index}`, message)));
	const active = await emit(harness, "context", { messages: structuredClone(outgoing) }) as any;
	assert.equal(hasResultA(active.messages), hasCallA(active.messages), "the active request keeps call A and result A paired");

	harness.setBranch([...journal, ...tail].map((message, index) => entry(`entry-${index}`, message)));
	const completed = await emit(harness, "context", { messages: structuredClone([...outgoing, ...tail]) }) as any;
	assert.equal(harness.abortCalls(), 0, harness.notifications.map(({ message }) => message).join("\n"));
	assert.equal(hasResultA(completed.messages), hasCallA(completed.messages), "the replayed cut keeps call A and result A paired");
	assert.equal(hasMarker(completed.messages, "NEXT_REQUEST"), true);
});

// The reply was measured while the old request was still in context, so its usage counts it.
const staleUsage = () => Object.freeze({ input: 1_100, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: 1_150 });
const usageOf = (tokens: number) => Object.freeze({ input: tokens - 50, output: 50, cacheRead: 0, cacheWrite: 0, totalTokens: tokens });
const SYSTEM = Object.freeze({ role: "system" as const, content: "SYSTEM_PROMPT", timestamp: 0 });
const piEstimate = (messages: readonly object[]) => estimateContextTokens(convertToLlm(messages as any)).tokens;
const pagingSettings = (tokenBudget: number, trimToTokens: number) =>
	({ globalSettings: { contextPaging: { enabled: true, tokenBudget, trimToTokens } }, projectTrusted: false });

/**
 * Runs one request through both hooks as Pi's runner does: `context` sees the request without system
 * messages, and Pi restores them afterwards. When the handler returned different message objects, Pi
 * keeps one combined system message at the head. `context_with_system` then sees the full request.
 * Returns the full request.
 */
async function send(harness: ReturnType<typeof createHarness>, full: readonly any[]) {
	const visible = full.filter((message) => message.role !== "system");
	const returned = (await emit(harness, "context", { messages: visible }) as any)?.messages ?? visible;
	const same = returned.length === visible.length && returned.every((message: any, index: number) => message === visible[index]);
	const head = getCurrentSystemMessage(full as any);
	const restored = same ? [...full] : head ? [head, ...returned] : returned;
	const sent = (await emit(harness, "context_with_system", { messages: restored }) as any)?.messages ?? restored;
	assert.equal(harness.abortCalls(), 0, harness.notifications.map(({ message }) => message).join("\n"));
	return sent;
}

const saveBranch = (harness: ReturnType<typeof createHarness>, messages: readonly object[]) =>
	harness.setBranch(messages.map((message, index) => entry(`entry-${index}`, message)));

/** Ends a reply as Pi does: extensions see `message_end` first, then Pi saves the message. */
async function endReply(harness: ReturnType<typeof createHarness>, reply: object) {
	await emit(harness, "message_end", { type: "message_end", message: reply });
	harness.setBranch([...harness.branch(), entry(`reply-${harness.branch().length}`, reply)]);
}

/** Sends `first`, ends `reply` for it, then sends `second` in the same session. */
async function afterMeasuredReply(first: readonly object[], reply: any, second: readonly object[], budget = [50_000, 40_000]) {
	const harness = createHarness(pagingSettings(budget[0]!, budget[1]!));
	saveBranch(harness, first);
	const firstSent = await send(harness, first);
	await endReply(harness, reply);
	const sent = await send(harness, second) as any[];
	return { harness, firstSent, sent };
}

/** Starts a new process on a saved branch, as after a restart. */
async function restart(branch: readonly object[], budget: readonly number[]) {
	const harness = createHarness(pagingSettings(budget[0]!, budget[1]!));
	harness.setBranch([...branch]);
	await emit(harness, "session_start", { type: "session_start", reason: "resume" });
	return harness;
}

const TRIM_BUDGET = [1_500, 1_000];

/** A measured reply, then a request that paging trims. */
async function recordedTrim(t: any, beforeReply: readonly object[] = []) {
	const records = t.mock.method(ContextUsageTracker.prototype, "recordSelection");
	const first = [
		SYSTEM, at(user(`OLD_REQUEST ${"x".repeat(4_000)}`), 1), at(assistant("OLD_REPLY"), 2),
		...beforeReply, at(user("MID_REQUEST"), 4),
	];
	const reply = at(assistant("MID_REPLY", usageOf(1_350)), 5);
	const second = [...first, reply, at(user(`NEW_REQUEST ${"n".repeat(2_000)}`), 6)];
	const { harness, firstSent, sent } = await afterMeasuredReply(first, reply, second, TRIM_BUDGET);
	assert.equal(hasMarker(firstSent, "OLD_REQUEST"), true, "the first request fits the budget");
	assert.equal(hasMarker(sent, "OLD_REQUEST"), false, "paging trims the old request");
	const kept = sent.findIndex((message: any) => marker(message) === "MID_REPLY");
	assert.ok(kept > 0, "the measured reply is kept");
	const removed = sentCost(firstSent) - sentCost(sent.slice(0, kept));
	const recorded = records.mock.calls.at(-1)!.arguments[0] as any[];
	return { harness, second, reply, sent, recorded, removed, trailing: sentCost(sent.slice(kept + 1)) };
}

test("after a trim, a recorded reply is lowered by exactly the history removed since it was measured", async (t) => {
	const { reply, sent, recorded, removed, trailing } = await recordedTrim(t);

	assert.ok(removed > 700, `removed ${removed}`);
	assert.equal(piEstimate(sent), 1_350 - removed + trailing);
	assert.deepEqual(reply.usage, usageOf(1_350), "the saved message keeps its measured usage");
	const tracked = recorded.find((message) => marker(message) === "MID_REPLY");
	assert.deepEqual(tracked.usage, usageOf(1_350), "the usage tracker records the measured usage");
});

test("after a trim, output left out of the provider request takes no room from the reply", async (t) => {
	const shell = {
		role: "bashExecution" as const, command: "cat notes.txt", output: "s".repeat(600), exitCode: 0,
		cancelled: false, truncated: false, excludeFromContext: true, timestamp: 4,
	};
	const withShell = convertToLlm((await recordedTrim(t, [shell])).sent);
	const without = convertToLlm((await recordedTrim(t)).sent);

	const sent = estimateContextTokens(without).tokens;
	assert.equal(estimateContextTokens(withShell).tokens, sent, "Pi counts only what reaches the provider");
	const model = { contextWindow: sent + 8_000 } as any;
	assert.equal(clampMaxTokensToContext(model, { messages: withShell } as any, 16_384), 8_000 - 4_096);
});

test("request sizes are saved in the session, so a restart sends what a live session sends", async (t) => {
	const { harness, second, sent } = await recordedTrim(t);
	const records = harness.branch().filter((item: any) => item.type === "custom");
	assert.deepEqual(records.map((item: any) => item.customType), ["context-paging-request-size"]);

	const restarted = await restart(harness.branch(), TRIM_BUDGET);
	const trimmed = await send(restarted, second);
	assert.deepEqual(trimmed, sent);

	// This reply is measured on a request paging had already trimmed. After a restart it must be
	// lowered only by what shrank since, not by the earlier trim a second time.
	const reply = at(assistant("NEW_REPLY", usageOf(900)), 7);
	await endReply(restarted, reply);
	const next = [...second, reply, at(user("FOLLOW_UP"), 8)];
	const live = await send(restarted, next);
	const reloaded = await restart(restarted.branch(), TRIM_BUDGET);
	const again = await send(reloaded, next);
	assert.deepEqual(again, live);
	const kept = again.findIndex((message: any) => marker(message) === "NEW_REPLY");
	const shrunk = sentCost(trimmed) - sentCost(again.slice(0, kept));
	assert.ok(shrunk >= 0);
	assert.equal(piEstimate(again), 900 - shrunk + sentCost(again.slice(kept + 1)));
});

test("a system change before the reply is not mistaken for removed history", async () => {
	// Pi sends system messages merged into one head, so the replaced section text was never measured.
	const system = { ...SYSTEM, sections: { project_context: `CONTEXT ${"p".repeat(8_000)}` } };
	const patch = { role: "system" as const, content: "", sections: { project_context: "CONTEXT short" }, timestamp: 3 };
	const first = [
		system, at(user(`OLD_REQUEST ${"x".repeat(4_000)}`), 1), at(assistant("OLD_REPLY"), 2), patch, at(user("MID_REQUEST"), 4),
	];
	const merged = (messages: readonly any[]) => {
		const head = getCurrentSystemMessage(messages as any);
		return (head ? estimateTokens(head as any) : 0) + sentCost(messages.filter((message) => message.role !== "system"));
	};
	const harness = createHarness(pagingSettings(TRIM_BUDGET[0]!, TRIM_BUDGET[1]!));
	saveBranch(harness, first);
	const firstSent = await send(harness, first);
	assert.equal(firstSent.filter((message: any) => message.role === "system").length, 2, "the first request keeps system messages in place");
	const reply = at(assistant("MID_REPLY", usageOf(merged(firstSent))), 5);
	await endReply(harness, reply);
	const sent = await send(harness, [...first, reply, at(user(`NEW_REQUEST ${"n".repeat(2_000)}`), 6)]);
	assert.equal(hasMarker(sent, "OLD_REQUEST"), false, "paging trims the old request");

	const kept = sent.findIndex((message: any) => marker(message) === "MID_REPLY");
	assert.equal(sent[kept].usage.totalTokens, merged(sent.slice(0, kept)), "usage matches the merged prefix that is sent");
});

test("sizes recorded while paging was off let a later trim lower usage", async () => {
	const harness = createHarness(pagingSettings(TRIM_BUDGET[0]!, TRIM_BUDGET[1]!));
	await runPagingCommand(harness, "off");
	const first = [
		SYSTEM, at(user(`OLD_REQUEST ${"x".repeat(4_000)}`), 1), at(assistant("OLD_REPLY"), 2), at(user("MID_REQUEST"), 3),
	];
	saveBranch(harness, first);
	const firstSent = await send(harness, first);
	assert.deepEqual(firstSent, first, "paging off leaves the request unchanged");
	const reply = at(assistant("MID_REPLY", usageOf(1_350)), 5);
	await endReply(harness, reply);
	assert.equal(harness.branch().filter((item: any) => item.type === "custom").length, 1, "the size is saved while paging is off");

	await runPagingCommand(harness, "on");
	const sent = await send(harness, [...first, reply, at(user(`NEW_REQUEST ${"n".repeat(2_000)}`), 6)]);
	assert.equal(hasMarker(sent, "OLD_REQUEST"), false, "paging trims the old request");
	const kept = sent.findIndex((message: any) => marker(message) === "MID_REPLY");
	const removed = sentCost(firstSent) - sentCost(sent.slice(0, kept));
	assert.ok(removed > 700, `removed ${removed}`);
	assert.equal(piEstimate(sent), 1_350 - removed + sentCost(sent.slice(kept + 1)));
});

test("an aborted reply that providers drop earns no room when paging removes it", async () => {
	const harness = createHarness(pagingSettings(50_000, 40_000));
	await runPagingCommand(harness, "off");
	const partial = at({ ...assistant(`PARTIAL ${"a".repeat(24_000)}`, usageOf(0), "aborted") }, 2);
	const first = [SYSTEM, at(user("FIRST"), 1), partial, at(user("RETRY"), 3)];
	saveBranch(harness, first);
	await send(harness, first);
	const reply = at(assistant("REPLY", usageOf(1_000)), 4);
	await endReply(harness, reply);

	await runPagingCommand(harness, "on");
	const sent = await send(harness, [...first, reply, at(user("NEXT_REQUEST"), 5)]);
	assert.equal(hasMarker(sent, "PARTIAL"), false, "paging leaves out the aborted reply");
	assert.equal(sent.find((message: any) => marker(message) === "REPLY"), reply, "usage stays measured");
});

test("thinking from an earlier turn earns no room when it is removed", async () => {
	const thought = at({
		role: "assistant" as const, stopReason: "stop", usage: usageOf(100),
		content: [{ type: "thinking" as const, thinking: "t".repeat(8_000) }, { type: "text" as const, text: "OLD_REPLY" }],
	}, 2);
	const first = [SYSTEM, at(user("OLD_REQUEST"), 1), thought, at(user("MID_REQUEST"), 3)];
	const reply = at(assistant("MID_REPLY", usageOf(1_000)), 4);
	const next = at(user("NEXT_REQUEST"), 5);
	// An earlier handler deletes the old turn; only its text was measured.
	const { sent } = await afterMeasuredReply(first, reply, [SYSTEM, at(user("MID_REQUEST"), 3), reply, next]);
	const textOnly = { ...thought, content: [thought.content[1]] };
	const removed = sentCost([first[1]!]) + estimateTokens(textOnly as any);
	assert.equal(piEstimate(sent), 1_000 - removed + estimateTokens(next as any));
});

test("a model switch while a reply streams keeps that reply's size", async () => {
	const harness = createHarness(pagingSettings(50_000, 40_000));
	const request = [SYSTEM, at(user("PROMPT"), 1)];
	saveBranch(harness, request);
	await send(harness, request);
	await emit(harness, "model_select", {});
	await endReply(harness, at(assistant("REPLY", usageOf(500)), 2));
	assert.deepEqual(harness.branch().filter((item: any) => item.type === "custom").map((item: any) => item.data.replyTimestamp), [2]);
});

test("a timestamp recorded twice in the session gives that reply no size", async (t) => {
	const { harness, second, reply } = await recordedTrim(t);
	const record = harness.branch().find((item: any) => item.type === "custom");
	const restarted = await restart([...harness.branch(), { ...record, id: "duplicate-record" }], TRIM_BUDGET);
	const sent = await send(restarted, second);
	assert.equal(sent.find((message: any) => marker(message) === "MID_REPLY"), reply);
});

test("every recorded reply is lowered, not only the newest", async () => {
	const oldRequest = at(user(`OLD_REQUEST ${"o".repeat(4_000)}`), 1);
	const first = [SYSTEM, oldRequest, at(user("FIRST"), 2)];
	const firstReply = at(assistant("FIRST_REPLY", usageOf(1_100)), 3);
	const second = [...first, firstReply, at(user("SECOND"), 4)];
	const secondReply = at(assistant("SECOND_REPLY", usageOf(1_200)), 5);
	const next = at(user("NEXT_REQUEST"), 6);
	const harness = createHarness(pagingSettings(50_000, 40_000));
	saveBranch(harness, first);
	await send(harness, first);
	await endReply(harness, firstReply);
	await send(harness, second);
	await endReply(harness, secondReply);
	// An earlier handler deletes the old request before both replies.
	const sent = await send(harness, [SYSTEM, ...second.slice(2), secondReply, next]);
	const removed = estimateTokens(oldRequest as any);
	assert.equal(sent.find((message: any) => marker(message) === "FIRST_REPLY").usage.totalTokens, 1_100 - removed);
	assert.equal(sent.find((message: any) => marker(message) === "SECOND_REPLY").usage.totalTokens, 1_200 - removed);
});

test("past the record limit, the oldest sizes are dropped and the newest kept", async (t) => {
	const { harness, second, sent } = await recordedTrim(t);
	const record = harness.branch().find((item: any) => item.type === "custom");
	// Older records for replies not in the request, saved before the real one.
	const older = Array.from({ length: 300 }, (_, index) => ({
		...record, id: `older-${index}`, data: { replyTimestamp: 1_000_000 + index, tokens: 1 },
	}));
	const restarted = await restart([...older, ...harness.branch()], TRIM_BUDGET);
	assert.deepEqual(await send(restarted, second), sent, "the newest record still lowers usage");
});

test("request sizes survive a model switch", async () => {
	const prompt = at(user(`SKILL_PROMPT ${"k".repeat(8_000)}`), 1);
	const reply = at(assistant("SKILL_REPLY", usageOf(2_500)), 2);
	const next = at(user("NEXT_REQUEST"), 3);
	const stub = { ...prompt, content: "SKILL_PROMPT [stubbed]" };
	const harness = createHarness(pagingSettings(50_000, 40_000));
	saveBranch(harness, [SYSTEM, prompt]);
	const first = await send(harness, [SYSTEM, prompt]);
	await endReply(harness, reply);
	await emit(harness, "model_select", {});
	const sent = await send(harness, [SYSTEM, stub, reply, next]);
	assert.equal(piEstimate(sent), 2_500 - (sentCost(first) - sentCost([SYSTEM, stub])) + sentCost([next]));
});

test("a reply without a recorded size keeps its measured usage", async () => {
	// A session saved before paging recorded sizes: an earlier handler stubs the prompt, and saved
	// system messages that the `context` event leaves out were sent too.
	const prompt = user(`SKILL_PROMPT ${"k".repeat(8_000)}`);
	const reply = assistant("SKILL_REPLY", staleUsage());
	const next = user("NEXT_REQUEST");
	const stub = { ...prompt, content: "SKILL_PROMPT [stubbed]" };
	const bigSystem = { ...SYSTEM, content: `SYSTEM_PROMPT ${"y".repeat(2_000)}` };
	const harness = await restart([bigSystem, prompt, reply, next].map((message, index) => entry(`entry-${index}`, message)), [10_000, 8_000]);
	const sent = await send(harness, [bigSystem, stub, reply, next]);
	assert.equal(sent[2], reply);
});

test("measured usage never rises when an earlier handler adds messages before the reply", async () => {
	const prompt = at(user("PROMPT"), 1);
	const lowReply = at(assistant("REPLY", usageOf(60)), 2);
	const injected = at(user(`INJECTED ${"i".repeat(2_000)}`), 1);
	const next = at(user("NEXT_REQUEST"), 3);
	const { sent } = await afterMeasuredReply([SYSTEM, prompt], lowReply, [SYSTEM, prompt, injected, lowReply, next]);
	assert.equal(sent[3], lowReply);
});

test("lowering usage keeps system messages where they were", async () => {
	const prompt = at(user(`SKILL_PROMPT ${"k".repeat(8_000)}`), 1);
	const update = at({ role: "system" as const, content: "SYSTEM_UPDATE", timestamp: 0 }, 2);
	const reply = at(assistant("SKILL_REPLY", usageOf(2_500)), 3);
	const next = at(user("NEXT_REQUEST"), 4);
	// An earlier handler stubs the prompt in place, so the `context` event keeps its message objects.
	const stub = { ...prompt, content: "SKILL_PROMPT [stubbed]" };
	const { sent } = await afterMeasuredReply([SYSTEM, prompt, update], reply, [SYSTEM, stub, update, reply, next]);

	assert.deepEqual(sent.map((message: any) => message.role), ["system", "user", "system", "assistant", "user"]);
	assert.ok(sent[3].usage.totalTokens < 2_500, "the reply's usage is lowered");
});

test("a reply whose timestamp is not unique keeps its measured usage", async () => {
	const first = at(user("FIRST"), 1);
	const firstReply = at(assistant("FIRST_REPLY", staleUsage()), 5);
	const second = at(user(`SECOND ${"s".repeat(4_000)}`), 6);
	const secondReply = at(assistant("SECOND_REPLY", usageOf(1_400)), 5);
	const next = at(user("NEXT_REQUEST"), 7);
	const stub = { ...second, content: "SECOND [stubbed]" };
	// The recorded size belongs to the second reply, but its timestamp also matches the first.
	const { sent } = await afterMeasuredReply(
		[SYSTEM, first, firstReply, second], secondReply, [SYSTEM, first, firstReply, stub, secondReply, next],
	);
	assert.equal(sent[2], firstReply);
	assert.equal(sent[4], secondReply);
});

test("a failure while lowering usage warns and sends measured usage", async () => {
	const harness = createHarness(pagingSettings(10_000, 8_000));
	const reply = at(assistant("REPLY", staleUsage()), 2);
	const messages = [SYSTEM, at(user("PROMPT"), 1), reply, at(user("NEXT_REQUEST"), 3)];
	saveBranch(harness, messages);
	await emit(harness, "context", { messages: messages.slice(1) });
	// A later handler left a malformed message that paging cannot size.
	const result = await emit(harness, "context_with_system", { messages: [...messages, { role: "user", content: null, timestamp: 4 }] });

	assert.equal(result, undefined, "Pi sends the request as it was");
	assert.equal(harness.abortCalls(), 0);
	assert.ok(harness.notifications.some(({ message, level }) => level === "warning" && message.includes("reply limit")));
});

test("measured usage is lowered by exactly what an earlier handler removed before the reply", async () => {
	const oldRequest = at(user(`OLD_REQUEST ${"o".repeat(4_000)}`), 1);
	const oldReply = at(assistant("OLD_REPLY"), 2);
	const shell = {
		role: "bashExecution" as const, command: "cat notes.txt", output: "s".repeat(4_000), exitCode: 0,
		cancelled: false, truncated: false, excludeFromContext: true, timestamp: 3,
	};
	const request = at(user("MID_REQUEST"), 4);
	const measured = usageOf(5_050);
	const reply = at(assistant("MID_REPLY", measured), 5);
	const next = at(user("NEXT_REQUEST"), 6);
	const first = [SYSTEM, oldRequest, oldReply, shell, request];

	// An earlier handler deletes the old turn: the rest is an exact subsequence of the saved session.
	const deleted = (await afterMeasuredReply(first, reply, [SYSTEM, shell, request, reply, next])).sent;
	const removed = estimateTokens(oldRequest as any) + estimateTokens(oldReply as any);
	// The `!!` output was left out of the measured request too, so it must not be subtracted again.
	assert.equal(piEstimate(deleted), 5_050 - removed + estimateTokens(next as any));
	assert.deepEqual(reply.usage, measured, "the saved reply keeps its measured usage");

	// Messages added after the reply leave the measured prefix, and so its usage, alone.
	const added = at(user(`ADDED_AFTER ${"a".repeat(400)}`), 6);
	const appended = (await afterMeasuredReply(first, reply, [...first, reply, added, next])).sent;
	assert.equal(appended[5], reply, "usage stays measured when only later messages change");
});

test("measured usage follows a tool call that an earlier handler shortened", async () => {
	const request = at(user("REQUEST"), 1);
	const longCall = toolAssistant("call-1");
	const call = at({
		...longCall, content: [{ ...longCall.content[0], arguments: { path: "x".repeat(4_000) } }],
		usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0 }, stopReason: "toolUse",
	}, 2);
	const output = at(result("call-1", "RESULT"), 3);
	const reply = at(assistant("REPLY", usageOf(3_050)), 4);
	const next = at(user("NEXT_REQUEST"), 5);
	const shortened = { ...call, content: [{ ...call.content[0], arguments: { path: "x" } }] };

	const { sent } = await afterMeasuredReply([SYSTEM, request, call, output], reply, [SYSTEM, request, shortened, output, reply, next]);
	const shrunk = estimateTokens(call as any) - estimateTokens(shortened as any);
	assert.ok(shrunk > 900);
	assert.equal(piEstimate(sent), 3_050 - shrunk + estimateTokens(next as any));
});

test("removing images that Pi may never have sent earns the reply no room", async () => {
	const image = { type: "image" as const, data: "i".repeat(8_000), mimeType: "image/png" };
	const request = at({ role: "user" as const, content: [{ type: "text" as const, text: "LOOK" }, ...Array(8).fill(image)], timestamp: 1 }, 1);
	const reply = at(assistant("REPLY", usageOf(20_050)), 2);
	const next = at(user("NEXT_REQUEST"), 3);
	// With `images.blockImages`, Pi sends this same placeholder in place of the images.
	const blocked = { ...request, content: [{ type: "text" as const, text: "LOOK" }, { type: "text" as const, text: "Image reading is disabled." }] };

	const { sent } = await afterMeasuredReply([SYSTEM, request], reply, [SYSTEM, blocked, reply, next]);
	assert.equal(sent[2], reply);
});

test("paging never raises the usage of any reply, whichever one Pi reads", async () => {
	// A stub newer than the last reply makes Pi read the earlier reply instead.
	const prompt = at(user(`PROMPT ${"p".repeat(8_000)}`), 1);
	const early = at(assistant("EARLY_REPLY", staleUsage()), 2);
	const savedPrompt = at(user(`SAVED ${"q".repeat(8_000)}`), 10);
	const stub = { ...savedPrompt, content: "SAVED [stubbed]" };
	const late = at(assistant("LATE_REPLY", usageOf(50_000)), 3);
	const next = at(user("NEXT_REQUEST"), 4);
	const outgoing = [SYSTEM, prompt, early, stub, late, next];
	const { sent } = await afterMeasuredReply([SYSTEM, prompt, early, savedPrompt], late, outgoing);

	assert.ok(piEstimate(sent) <= piEstimate(outgoing), "paging never raises Pi's estimate");
	assert.equal(sent[2], early, "a reply without a recorded size keeps its measured usage");
	assert.ok(sent[4].usage.totalTokens < 50_000, "the recorded reply is lowered");
});

test("a skipped reply without usage does not abort the request", async () => {
	const prompt = at(user("PROMPT"), 100);
	const imported = { ...at(assistant("IMPORTED"), 50), usage: null };
	const savedPrompt = at(user(`SAVED ${"q".repeat(8_000)}`), 150);
	const stub = { ...savedPrompt, content: "STUB" };
	const reply = at(assistant("REPLY", usageOf(2_500)), 200);
	const next = at(user("NEXT_REQUEST"), 300);
	const { sent } = await afterMeasuredReply(
		[SYSTEM, prompt, imported, savedPrompt], reply, [SYSTEM, prompt, imported, stub, reply, next],
	);
	assert.ok(piEstimate(sent) < 2_500);
});

test("uses measured anchors across repeated paged requests with a protected tool continuation", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 400 } },
		projectTrusted: false,
	});
	const old = user(`OLD_RESTORED ${"x".repeat(2_000)}`);
	const requestA = user("REQUEST_A");
	const instructionA = user("OUTGOING_A");
	harness.setBranch([entry("old", old), entry("request-a", requestA)]);
	const selectedA = await emit(harness, "context", { messages: [old, requestA, instructionA] }) as any;
	assert.equal(hasMarker(selectedA.messages, "OLD_RESTORED"), false);
	assert.equal(hasMarker(selectedA.messages, "OUTGOING_A"), true);
	assert.equal(selectedA.messages.filter((message: any) => marker(message).includes("Context paging notice")).length, 1);

	const responseA = assistant(`RESPONSE_A ${"y".repeat(2_000)}`, { input: 10, output: 10, cacheRead: 20, cacheWrite: 10 });
	const requestB = user("REQUEST_B");
	const callB = toolAssistant("request-b-call");
	const resultB = result("request-b-call", `RESULT_B ${"x".repeat(800)}`);
	const instructionB = user("OUTGOING_B");
	harness.setBranch([
		entry("old", old), entry("request-a", requestA), entry("response-a", responseA),
		entry("request-b", requestB), entry("call-b", callB), entry("result-b", resultB),
	]);
	await emit(harness, "turn_end", { message: responseA });
	harness.setContextUsage({ tokens: statusTokens(50, [requestB, callB, resultB]), contextWindow: 64_000, percent: 1 });
	const selectedB = await emit(harness, "context", { messages: [old, requestA, responseA, requestB, callB, resultB, instructionB] }) as any;
	assert.equal(hasMarker(selectedB.messages, "OLD_RESTORED"), false);
	assert.equal(hasMarker(selectedB.messages, "REQUEST_A"), true, "measured usage retains the previous request");
	assert.equal(hasMarker(selectedB.messages, "REQUEST_B"), true);
	assert.equal(hasMarker(selectedB.messages, "RESULT_B"), true);
	assert.equal(hasMarker(selectedB.messages, "OUTGOING_B"), true);
	assert.equal(selectedB.messages.filter((message: any) => marker(message).includes("Context paging notice")).length, 1);

	const responseB = assistant(`RESPONSE_B ${"z".repeat(2_000)}`, { input: 10, output: 10, cacheRead: 30, cacheWrite: 10 });
	const requestC = user("REQUEST_C");
	const instructionC = user("OUTGOING_C");
	harness.setBranch([...harness.branch(), entry("response-b", responseB), entry("request-c", requestC)]);
	await emit(harness, "turn_end", { message: responseB });
	harness.setContextUsage({ tokens: statusTokens(60, [requestC]), contextWindow: 64_000, percent: 1 });
	const selectedC = await emit(harness, "context", {
		messages: [old, requestA, responseA, requestB, callB, resultB, responseB, requestC, instructionC],
	}) as any;
	assert.equal(hasMarker(selectedC.messages, "OLD_RESTORED"), false);
	assert.equal(hasMarker(selectedC.messages, "RESULT_B"), true);
	assert.equal(hasMarker(selectedC.messages, "REQUEST_C"), true);
	assert.equal(hasMarker(selectedC.messages, "OUTGOING_C"), true);
	assert.equal(selectedC.messages.filter((message: any) => marker(message).includes("Context paging notice")).length, 1);

	const fallback = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 400 } }, projectTrusted: false,
	});
	fallback.setBranch([
		entry("old", old), entry("request-a", requestA), entry("response-a", responseA),
		entry("request-b", requestB), entry("call-b", callB), entry("result-b", resultB),
	]);
	fallback.setContextUsage({ tokens: statusTokens(50, [requestB, callB, resultB]) });
	const fallbackB = await emit(fallback, "context", {
		messages: [old, requestA, responseA, requestB, callB, resultB, instructionB],
	}) as any;
	assert.equal(hasMarker(fallbackB.messages, "REQUEST_A"), false, "fallback must evict the marker measured B retains");
	assert.equal(hasMarker(fallbackB.messages, "REQUEST_B"), true);
	assert.equal(hasMarker(fallbackB.messages, "RESULT_B"), true);
	assert.equal(hasMarker(fallbackB.messages, "OUTGOING_B"), true);
	fallback.setBranch(harness.branch());
	fallback.setContextUsage({ tokens: statusTokens(60, [requestC]) });
	const fallbackC = await emit(fallback, "context", {
		messages: [old, requestA, responseA, requestB, callB, resultB, responseB, requestC, instructionC],
	}) as any;
	assert.equal(hasMarker(fallbackC.messages, "RESULT_B"), false, "fallback must evict the tool result measured C retains");
	assert.equal(hasMarker(fallbackC.messages, "REQUEST_C"), true);
	assert.equal(hasMarker(fallbackC.messages, "OUTGOING_C"), true);
	assert.equal(harness.abortCalls(), 0);
	assert.equal(fallback.abortCalls(), 0);
});

test("uses outgoing-only provenance for measured anchors and clears it after projection failure", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 220 } },
		projectTrusted: false,
	});
	const actual = user(`ACTUAL_REQUEST ${"x".repeat(300)}`);
	const injected = user("outgoing extension instruction");
	harness.setBranch([entry("actual", actual)]);
	assert.equal(hasMarker((await emit(harness, "context", { messages: [actual, injected] }) as any).messages, "ACTUAL_REQUEST"), true);

	const response = assistant("MODEL_RESPONSE ".repeat(40), { totalTokens: 51 });
	harness.setBranch([entry("actual", actual), entry("response", response)]);
	await emit(harness, "turn_end", { message: response });
	const next = user("NEXT_REQUEST");
	const canonical = [actual, response, next];
	harness.setBranch([...harness.branch(), entry("next", next)]);
	harness.setContextUsage({ tokens: statusTokens(51, [next]), contextWindow: 64_000, percent: 1 });
	const measured = await emit(harness, "context", { messages: canonical }) as any;
	assert.equal(hasMarker(measured.messages, "ACTUAL_REQUEST"), true, "the outgoing instruction removal is calibrated");

	harness.setBranchError(new Error("PROJECTION_FAILURE"));
	const fallback = await emit(harness, "context", { messages: canonical }) as any;
	assert.equal(hasMarker(fallback.messages, "ACTUAL_REQUEST"), false, "unknown branch state must not reuse measured usage");
	assert.match(harness.notifications.at(-1)?.message ?? "", /PROJECTION_FAILURE/);
});

test("counts a persisted system/tool update once at the measured threshold for both outgoing shapes", async () => {
	for (const includeSystem of [false, true]) {
		const harness = createHarness({
			globalSettings: { contextPaging: { enabled: true, tokenBudget: 111 } }, projectTrusted: false,
		});
		const actual = user("ACTUAL_REQUEST");
		const response = assistant("answer", { totalTokens: 100 });
		const update = { role: "system", content: "s".repeat(24), toolsAdded: [{ name: "t" }] };
		const next = user("next");
		harness.setBranch([entry("actual", actual)]);
		await emit(harness, "context", { messages: [actual] });
		await emit(harness, "turn_end", { message: response });
		harness.setBranch([entry("actual", actual), entry("response", response), entry("update", update), entry("next", next)]);
		const oldSystem = harness.ctx.getSystemPrompt();
		harness.ctx.getSystemPrompt = () => oldSystem + "s".repeat(40);
		const status = statusTokens(100, [update, next]);
		assert.equal(status, 111);
		harness.setContextUsage({ tokens: status });
		const messages = includeSystem ? [actual, response, update, next] : [actual, response, next];
		const selected = await emit(harness, "context", { messages: structuredClone(messages) }) as any;
		assert.deepEqual(selected.messages, messages, `111-token request fits without paging (system metadata: ${includeSystem})`);
		assert.equal(hasMarker(selected.messages, "ACTUAL_REQUEST"), true);
		assert.equal(hasMarker(selected.messages, "next"), true);
		assert.equal(hasNotice(selected.messages), false);
		assert.equal(harness.abortCalls(), 0);
	}
});

test("resumes measured accounting from projected compaction and context-edit messages", async () => {
	for (const type of ["compaction", "context_edit"] as const) {
		const harness = createHarness({
			globalSettings: { contextPaging: { enabled: true, tokenBudget: 220 } },
			projectTrusted: false,
		});
		const replaced = user(`REPLACED_${type} ${"x".repeat(2_000)}`);
		const summary = user(`PROJECTED_${type} ${"x".repeat(400)}`);
		const response = assistant(`RESPONSE_${type} ${"y".repeat(600)}`, { totalTokens: 50 });
		const next = user(`NEXT_${type}`);
		harness.setBranch([
			entry("replaced", replaced),
			{ id: type, type, timestamp: "2026-09-21T00:00:00.000Z" } as any,
		]);
		harness.setProjectedMessages([summary]);
		await emit(harness, "context", { messages: [summary] });
		harness.setBranch([...harness.branch(), entry("response", response), entry("next", next)]);
		harness.setProjectedMessages([summary, response, next]);
		await emit(harness, "turn_end", { message: response });
		harness.setContextUsage({ tokens: statusTokens(50, [next]), contextWindow: 64_000, percent: 1 });

		const selected = await emit(harness, "context", { messages: [summary, response, next] }) as any;
		assert.equal(hasMarker(selected.messages, `PROJECTED_${type}`), true, `${type} projection restores measured accounting`);
		assert.equal(hasMarker(selected.messages, `NEXT_${type}`), true);
		assert.equal(harness.abortCalls(), 0);
		await emit(harness, "model_select", {});
		const fallback = await emit(harness, "context", { messages: [summary, response, next] }) as any;
		assert.equal(hasMarker(fallback.messages, `PROJECTED_${type}`), false, `${type} fallback must evict the measured marker`);
		assert.equal(hasMarker(fallback.messages, `NEXT_${type}`), true);
		assert.equal(harness.abortCalls(), 0);
	}
});

test("clears independently re-established measured accounting for lifecycle changes", async () => {
	const invalidators: Array<[string, (harness: ReturnType<typeof createHarness>) => Promise<void>]> = [
		["session tree", (harness) => emit(harness, "session_tree", {}).then(() => undefined)],
		["model", (harness) => emit(harness, "model_select", {}).then(() => undefined)],
		["context-paging off/on", async (harness) => {
			await runPagingCommand(harness, "off");
			await runPagingCommand(harness, "on");
		}],
		["compaction", (harness) => emit(harness, "session_compact", {}).then(() => undefined)],
		["session", (harness) => emit(harness, "session_start", { reason: "new" }).then(() => undefined)],
		["manual compaction", (harness) => emit(harness, "session_before_compact", { reason: "manual" }).then(() => undefined)],
		["context edit", async (harness) => {
			harness.setBranch([
				...harness.branch(),
				{ id: "edit", type: "context_edit", timestamp: "2026-09-21T00:00:00.000Z" } as any,
			]);
		}],
	];

	for (const [name, invalidate] of invalidators) {
		const harness = createHarness({
			globalSettings: { contextPaging: { enabled: true, tokenBudget: 220 } },
			projectTrusted: false,
		});
		const anchored = user(`ANCHOR_${name} ${"x".repeat(480)}`);
		const response = assistant(`RESPONSE_${name} ${"y".repeat(400)}`, { totalTokens: 50 });
		const next = user(`NEXT_${name}`);
		harness.setBranch([entry("anchored", anchored)]);
		await emit(harness, "context", { messages: [anchored] });
		assert.equal(harness.abortCalls(), 0, `${name} establishes an anchor`);
		harness.setBranch([entry("anchored", anchored), entry("response", response), entry("next", next)]);
		harness.setProjectedMessages([anchored, response, next]);
		await emit(harness, "turn_end", { message: response });
		harness.setContextUsage({ tokens: statusTokens(50, [next]), contextWindow: 64_000, percent: 1 });

		const measured = await emit(harness, "context", { messages: [anchored, response, next] }) as any;
		assert.equal(harness.abortCalls(), 0, `${name} uses its measured anchor`);
		assert.equal(hasMarker(measured.messages, `ANCHOR_${name}`), true, `${name} begins on the measured path`);
		await invalidate(harness);
		const fallback = await emit(harness, "context", { messages: [anchored, response, next] }) as any;
		assert.equal(hasMarker(fallback.messages, `ANCHOR_${name}`), false, `${name} falls back after invalidation`);
	}
});

test("fails closed when session settings cannot be parsed", async () => {
	const previousHome = process.env.HOME;
	const home = await mkdtemp(join(tmpdir(), "context-paging-settings-"));
	try {
		process.env.HOME = home;
		const agentDirectory = join(home, ".pi", "agent");
		const settingsPath = join(agentDirectory, "settings.json");
		await mkdir(agentDirectory, { recursive: true });
		await writeFile(settingsPath, JSON.stringify({ contextPaging: { enabled: true } }));
		const harness = createHarness(null);
		await emit(harness, "session_start", { reason: "startup" });
		assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), { cancel: true });

		await writeFile(settingsPath, "{");
		await assert.rejects(() => emit(harness, "session_start", { reason: "reload" }), SyntaxError);
		assert.equal(await emit(harness, "context", { messages: [user("unchanged")] }), undefined);
		assert.equal(await emit(harness, "session_before_compact", { reason: "threshold" }), undefined);
	} finally {
		if (previousHome === undefined) delete process.env.HOME;
		else process.env.HOME = previousHome;
		await rm(home, { recursive: true, force: true });
	}
});

test("does not rebuild the navigator during a context event", async () => {
	const harness = createHarness();
	const originalRebuild = HistoryNavigator.prototype.rebuild;
	let rebuilds = 0;
	HistoryNavigator.prototype.rebuild = function (items) {
		rebuilds++;
		return originalRebuild.call(this, items);
	};
	try {
		await emit(harness, "context", { messages: [user("canonical")] });
		assert.equal(rebuilds, 0);
	} finally {
		HistoryNavigator.prototype.rebuild = originalRebuild;
	}
});

test("refreshes lifecycle history and reuses navigation until visible history changes", async () => {
	const harness = createHarness();
	const originalRebuild = HistoryNavigator.prototype.rebuild;
	let rebuilds = 0;
	HistoryNavigator.prototype.rebuild = function (items) {
		rebuilds++;
		return originalRebuild.call(this, items);
	};
	try {
		harness.setBranch(branchFor("visible"));
		await emit(harness, "turn_end", {});
		assert.equal(rebuilds, 0);
		assert.deepEqual(await searchIds(harness, "visible"), ["user-visible"]);
		assert.equal(rebuilds, 1);
		assert.deepEqual(await searchIds(harness, "visible"), ["user-visible"]);
		assert.equal(rebuilds, 1);

		harness.setBranch([
			...branchFor("visible"),
			entry("paging-assistant", toolAssistant("paging-call", "search_history")),
			entry("paging-result", result("paging-call", "paging result")),
		]);
		await emit(harness, "turn_end", {});
		assert.equal(rebuilds, 1);
		assert.deepEqual(await searchIds(harness, "visible"), ["user-visible"]);
		assert.equal(rebuilds, 1);
		const read = harness.tools.find((tool) => tool.name === "read_context_output");
		await assert.rejects(() => read.execute("call", {
			historyId: "paging-assistant",
			source: "assistant",
			contentIndex: 0,
		}, undefined, undefined, harness.ctx), /not public recovery output/i);

		harness.setBranch(branchFor("replacement"));
		await emit(harness, "session_tree", {});
		assert.equal(rebuilds, 1);
		assert.deepEqual(await searchIds(harness, "replacement"), ["user-replacement"]);
		assert.equal(rebuilds, 2);
	} finally {
		HistoryNavigator.prototype.rebuild = originalRebuild;
	}
});

test("does not abort custom requests and preserves their canonical role", async () => {
	const harness = createHarness();
	const customOnly = custom("CUSTOM_ONLY_REQUEST");
	const customOnlyResult = await emit(harness, "context", { messages: [customOnly] }) as any;
	assert.deepEqual(customOnlyResult.messages, [customOnly]);
	assert.equal(customOnlyResult.messages[0].role, "custom");
	assert.equal(harness.abortCalls(), 0);

	const completedUser = user("COMPLETED_USER_REQUEST");
	const completedAnswer = { role: "assistant" as const, content: [{ type: "text" as const, text: "COMPLETED_USER_ANSWER" }], timestamp: 0 };
	const customFollowUp = custom("CUSTOM_FOLLOW_UP_REQUEST");
	const toolCall = toolAssistant("custom-follow-up-call");
	const toolResult = result("custom-follow-up-call", "CUSTOM_TOOL_RESULT");
	const followUpResult = await emit(harness, "context", {
		messages: [completedUser, completedAnswer, customFollowUp, toolCall, toolResult],
	}) as any;

	assert.deepEqual(followUpResult.messages, [completedUser, completedAnswer, customFollowUp, toolCall, toolResult]);
	assert.equal(followUpResult.messages[2].role, "custom");
	assert.equal(followUpResult.messages[3].content[0].id, "custom-follow-up-call");
	assert.equal(followUpResult.messages[4].toolCallId, "custom-follow-up-call");
	assert.equal(harness.abortCalls(), 0);
});

test("does not mutate stored history and generates transient notices", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 32_000 } },
		projectTrusted: false,
	});
	const canonicalMessages = [user(`old ${"x".repeat(300_000)}`), user("current")];
	const rawBefore = structuredClone(harness.branch());
	const canonicalBefore = structuredClone(canonicalMessages);
	const first = await emit(harness, "context", { messages: canonicalMessages }) as any;
	const second = await emit(harness, "context", { messages: canonicalMessages }) as any;
	assert.deepEqual(harness.branch(), rawBefore);
	assert.deepEqual(canonicalMessages, canonicalBefore);
	assert.equal(harness.abortCalls(), 0);
	assert.equal(harness.appendCalls(), 0);
	assert.equal(first.messages.filter((message: any) => marker(message).includes("Context paging notice")).length, 1);
	assert.equal(second.messages.filter((message: any) => marker(message).includes("Context paging notice")).length, 1);
	assert.match(marker(first.messages[0]), /Older context left the 32,000-token rolling window\./);
	assert.match(marker(second.messages[0]), /Older context left the 32,000-token rolling window\./);
	assert.equal(hasNotice(harness.branch().map((item: any) => item.message)), false);
});

test("cancels only automatic compaction and leaves disabled paging inert", async () => {
	const enabled = createHarness();
	assert.deepEqual(await emit(enabled, "session_before_compact", { reason: "threshold" }), { cancel: true });
	assert.deepEqual(await emit(enabled, "session_before_compact", { reason: "overflow" }), { cancel: true });
	assert.equal(await emit(enabled, "session_before_compact", { reason: "manual" }), undefined);

	const disabled = createHarness({ globalSettings: { contextPaging: { enabled: false } }, projectTrusted: false });
	for (const reason of ["threshold", "overflow", "manual"]) {
		assert.equal(await emit(disabled, "session_before_compact", { reason }), undefined);
	}
	const messages = [user("unchanged")];
	assert.equal(await emit(disabled, "context", { messages }), undefined);
});

test("context-paging status reports the effective state without changing it", async () => {
	for (const enabled of [true, false]) {
		const harness = createHarness({ globalSettings: { contextPaging: { enabled } }, projectTrusted: false });
		for (const args of ["", "status", "  status  "]) {
			await runPagingCommand(harness, args);
			assert.match(harness.notifications.at(-1)!.message, enabled ? /enabled/ : /disabled/);
			assert.equal(harness.notifications.at(-1)!.level, "info");
			assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), enabled ? { cancel: true } : undefined);
		}
	}
});

test("context-paging off leaves outgoing context unchanged while keeping recovery tools usable", async () => {
	const { harness, messages } = resetFixture();
	const before = structuredClone(harness.branch());
	await runPagingCommand(harness, "  off  ");
	assert.match(harness.notifications.at(-1)!.message, /disabled.*session/);
	assert.equal(await emit(harness, "context", { messages }), undefined);
	for (const reason of ["threshold", "overflow", "manual"]) {
		assert.equal(await emit(harness, "session_before_compact", { reason }), undefined);
	}
	assert.ok((await searchIds(harness, "RESET_A request")).includes("reset-0"));
	assert.deepEqual(harness.branch(), before);
	assert.equal(harness.appendCalls(), 0);
	assert.equal(harness.abortCalls(), 0);
});

test("context-paging on overrides disabled settings and uses the configured token budget", async () => {
	const { harness, messages } = resetFixture(false);
	await runPagingCommand(harness, "on");
	assert.match(harness.notifications.at(-1)!.message, /enabled.*session/);
	const selection = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(selection.messages, "RESET_A request"), false);
	assert.match(marker(selection.messages[0]), /1,000-token rolling window/);
	assert.ok((await searchIds(harness, "RESET_A request")).includes("reset-0"));
	for (const reason of ["threshold", "overflow"]) {
		assert.deepEqual(await emit(harness, "session_before_compact", { reason }), { cancel: true });
	}
	assert.equal(await emit(harness, "session_before_compact", { reason: "manual" }), undefined);
	assert.equal(harness.abortCalls(), 0);
});

test("context-paging rejects invalid arguments without changing state or a committed cut", async () => {
	const { harness, messages } = resetFixture();
	const first = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(first.messages, "RESET_A request"), false);
	harness.ctx.getSystemPrompt = () => "system";
	for (const args of ["enable", "on off", "status extra"]) {
		await runPagingCommand(harness, args);
		assert.equal(harness.notifications.at(-1)!.level, "warning");
		assert.match(harness.notifications.at(-1)!.message, /context-paging.*on.*off.*status/);
		const selection = await emit(harness, "context", { messages }) as any;
		assert.deepEqual(selection.messages, first.messages);
	}
	await runPagingCommand(harness, "off");
	await runPagingCommand(harness, "invalid");
	assert.equal(await emit(harness, "context", { messages }), undefined);
});

test("context-paging preserves a cut for status, repeated on, and off/on", async () => {
	const { harness, messages } = resetFixture();
	const first = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(first.messages, "RESET_A request"), false);
	harness.ctx.getSystemPrompt = () => "system";
	for (const args of ["", "status", "on", "on"]) {
		await runPagingCommand(harness, args);
		const selected = await emit(harness, "context", { messages }) as any;
		assert.deepEqual(selected.messages, first.messages);
	}
	await runPagingCommand(harness, "off");
	await runPagingCommand(harness, "on");
	const restored = await emit(harness, "context", { messages }) as any;
	assert.deepEqual(restored.messages, first.messages);
});

test("context-paging rotate advances the cut on the next request and supports an explicit token target", async () => {
	const { harness, messages } = resetFixture();
	harness.ctx.getSystemPrompt = () => "system";

	const before = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(before.messages, "RESET_A request"), true);
	assert.equal(hasNotice(before.messages), false);

	await runPagingCommand(harness, "rotate");
	assert.equal(harness.notifications.at(-1)!.level, "info");
	assert.match(harness.notifications.at(-1)!.message, /rotate to 625 tokens/);

	const rotated = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(rotated.messages, "RESET_A request"), false);
	assert.equal(hasMarker(rotated.messages, "RESET_C request"), true);
	assert.match(marker(rotated.messages[0]), /1,000-token rolling window/);

	const subsequent = await emit(harness, "context", { messages }) as any;
	assert.deepEqual(subsequent.messages, rotated.messages);

	await runPagingCommand(harness, "rotate 200");
	assert.match(harness.notifications.at(-1)!.message, /rotate to 200 tokens/);
	const deeper = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(deeper.messages, "RESET_C request"), false);
});

test("context-paging rotate reports its outcome and keeps a rotation queued across an aborted selection", async () => {
	const { harness, messages } = resetFixture();
	harness.ctx.getSystemPrompt = () => "system";
	await runPagingCommand(harness, "rotate");

	// A resident prompt over budget throws RESIDENT_INPUT_TOO_LARGE, so the provider call is aborted.
	harness.ctx.getSystemPrompt = () => "s".repeat(20_000);
	await emit(harness, "context", { messages });
	assert.equal(harness.abortCalls(), 1);
	assert.match(harness.notifications.at(-1)!.message, /aborted this provider call/);

	harness.ctx.getSystemPrompt = () => "system";
	const retried = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(retried.messages, "RESET_A request"), false);
	assert.equal(harness.notifications.at(-1)!.level, "info");
	assert.match(harness.notifications.at(-1)!.message, /rotated to [\d,]+ tokens/);

	// The rotation was consumed by the successful selection, so later requests neither rotate nor notify.
	const notified = harness.notifications.length;
	const subsequent = await emit(harness, "context", { messages }) as any;
	assert.deepEqual(subsequent.messages, retried.messages);
	assert.equal(harness.notifications.length, notified);

	await runPagingCommand(harness, "rotate");
	const unchanged = await emit(harness, "context", { messages }) as any;
	assert.deepEqual(unchanged.messages, retried.messages);
	assert.equal(harness.notifications.at(-1)!.level, "warning");
	assert.match(harness.notifications.at(-1)!.message, /skipped the rotation: context is already below/);
});

test("context-paging rotate does not claim the context is below the target when nothing older can be evicted", async () => {
	const harness = createHarness({ globalSettings: { contextPaging: { enabled: true, tokenBudget: 1_000 } }, projectTrusted: false });
	const messages = [user(`ROTATE_ACTIVE ${"x".repeat(2_400)}`)];
	harness.setBranch(messages.map((message, index) => entry(`rotate-${index}`, message)));
	harness.ctx.getSystemPrompt = () => "system";

	await runPagingCommand(harness, "rotate 50");
	const selected = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(selected.messages, "ROTATE_ACTIVE"), true);
	assert.equal(harness.notifications.at(-1)!.level, "warning");
	assert.match(harness.notifications.at(-1)!.message, /skipped the rotation: nothing older can be evicted/);
});

test("context-paging rotate rejects targets at or above the budget and shows the model-scaled target", async () => {
	const { harness, messages } = resetFixture();
	harness.ctx.getSystemPrompt = () => "system";
	for (const args of ["rotate 1000", "rotate 999999"]) {
		await runPagingCommand(harness, args);
		assert.equal(harness.notifications.at(-1)!.level, "warning");
		assert.match(harness.notifications.at(-1)!.message, /below the 1,000-token budget/);
	}
	const unrotated = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(unrotated.messages, "RESET_A request"), true);

	harness.ctx.model.contextWindow = 500;
	await runPagingCommand(harness, "rotate");
	assert.match(harness.notifications.at(-1)!.message, /rotate to 312 tokens/);

	harness.ctx.model.contextWindow = -1;
	await runPagingCommand(harness, "rotate");
	assert.equal(harness.notifications.at(-1)!.level, "warning");
	assert.match(harness.notifications.at(-1)!.message, /cannot rotate: .*context-window estimate is invalid/);
});

test("context-paging rotate rejects disabled sessions, bad targets, and clears across state resets", async () => {
	const disabled = resetFixture(false);
	disabled.harness.ctx.getSystemPrompt = () => "system";
	await runPagingCommand(disabled.harness, "rotate");
	assert.equal(disabled.harness.notifications.at(-1)!.level, "warning");
	assert.match(disabled.harness.notifications.at(-1)!.message, /disabled/);
	await runPagingCommand(disabled.harness, "on");
	const unrotated = await emit(disabled.harness, "context", { messages: disabled.messages }) as any;
	assert.equal(hasMarker(unrotated.messages, "RESET_A request"), true);

	for (const bad of ["rotate 0", "rotate -5", "rotate abc", "rotate 300 extra"]) {
		await runPagingCommand(disabled.harness, bad);
		assert.equal(disabled.harness.notifications.at(-1)!.level, "warning");
		assert.match(disabled.harness.notifications.at(-1)!.message, /Usage:.*rotate/);
	}

	for (const reset of ["session_tree", "session_compact"] as const) {
		const { harness, messages } = resetFixture();
		harness.ctx.getSystemPrompt = () => "system";
		await runPagingCommand(harness, "rotate");
		await emit(harness, reset, reset === "session_compact" ? { compactionEntry: { id: "c1" } } : {});
		const afterReset = await emit(harness, "context", { messages }) as any;
		assert.equal(hasMarker(afterReset.messages, "RESET_A request"), true);
	}

	const acrossModel = resetFixture();
	acrossModel.harness.ctx.getSystemPrompt = () => "system";
	await runPagingCommand(acrossModel.harness, "rotate");
	await emit(acrossModel.harness, "model_select", { model: acrossModel.harness.ctx.model });
	const rotatedAfterSwitch = await emit(acrossModel.harness, "context", { messages: acrossModel.messages }) as any;
	assert.equal(hasMarker(rotatedAfterSwitch.messages, "RESET_A request"), false);
	assert.equal(hasMarker(rotatedAfterSwitch.messages, "RESET_C request"), true);
});

test("context-paging resets its override at every session start", async () => {
	for (const enabled of [true, false]) {
		const harness = createHarness({ globalSettings: { contextPaging: { enabled } }, projectTrusted: false });
		for (const reason of ["startup", "new", "resume", "fork", "reload"]) {
			await runPagingCommand(harness, enabled ? "off" : "on");
			await emit(harness, "session_start", { reason });
			await runPagingCommand(harness, "status");
			assert.match(harness.notifications.at(-1)!.message, enabled ? /enabled/ : /disabled/);
			assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), enabled ? { cancel: true } : undefined);
		}
	}
});

test("context-paging keeps its override through branch navigation, model changes, and manual compaction", async () => {
	for (const enabled of [true, false]) {
		const harness = createHarness({ globalSettings: { contextPaging: { enabled } }, projectTrusted: false });
		await runPagingCommand(harness, enabled ? "off" : "on");
		for (const name of ["session_tree", "model_select", "session_compact"]) {
			await emit(harness, name, {});
			assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), enabled ? undefined : { cancel: true });
		}
	}
});

test("context-paging changes neither saved settings nor session entries", async () => {
	const previousHome = process.env.HOME;
	const home = await mkdtemp(join(tmpdir(), "context-paging-command-"));
	try {
		process.env.HOME = home;
		const agentDirectory = join(home, ".pi", "agent");
		const settingsPath = join(agentDirectory, "settings.json");
		await mkdir(agentDirectory, { recursive: true });
		for (const enabled of [true, false]) {
			const saved = JSON.stringify({ contextPaging: { enabled, tokenBudget: 96_000 }, unrelated: "unchanged" });
			await writeFile(settingsPath, saved);
			const harness = createHarness(null);
			await emit(harness, "session_start", { reason: "startup" });
			await runPagingCommand(harness, enabled ? "off" : "on");
			assert.equal(await readFile(settingsPath, "utf8"), saved);
			assert.equal(harness.appendCalls(), 0);
			await emit(harness, "session_start", { reason: "reload" });
			assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), enabled ? { cancel: true } : undefined);
		}
	} finally {
		if (previousHome === undefined) delete process.env.HOME;
		else process.env.HOME = previousHome;
		await rm(home, { recursive: true, force: true });
	}
});

// Frontier lifecycle: real selector/tracker, canonical custom projection, no provider calls.
function integrationFixture(kind: "completed" | "active" | "custom-active"): PagingFixture {
	const fixture = pagingFixture(kind);
	return fixtureFromEntries(fixture.entries.map((item) => {
		if (item.type !== "message") return item;
		if (kind === "completed" && item.id.startsWith("turn-old-")) {
			return { ...item, message: { ...item.message, content: [{ type: "text", text: `${item.id} payload ${"x".repeat(160_000)}` }] } } as typeof item;
		}
		if (kind !== "completed" && item.message.role === "toolResult") {
			return { ...item, message: { ...item.message, content: [{ type: "text", text: `${item.id} payload ${"x".repeat(140_000)}` }] } };
		}
		return item;
	}));
}

function fixtureHarness(fixture: PagingFixture) {
	const harness = createHarness({ globalSettings: { contextPaging: { tokenBudget: 128_000 } }, projectTrusted: false });
	harness.ctx.model.contextWindow = 128_000;
	harness.setBranch(fixture.entries);
	return harness;
}

function resetFixture(enabled = true) {
	const harness = createHarness({ globalSettings: { contextPaging: { enabled, tokenBudget: 1_000 } }, projectTrusted: false });
	const messages = ["RESET_A", "RESET_B", "RESET_C"].flatMap((id) => [user(`${id} request`), assistant(`${id} ${"x".repeat(960)}`)]);
	messages.push(user("RESET_ACTIVE"));
	harness.setBranch(messages.map((message, index) => entry(`reset-${index}`, message)));
	harness.ctx.getSystemPrompt = () => "s".repeat(2_000);
	return { harness, messages };
}

function projectedInvalidation(harness: ReturnType<typeof createHarness>, type: "context_edit" | "compaction", id: string) {
	const branch = harness.branch();
	const metadata = { id, parentId: branch.at(-1)!.id, timestamp: "2026-09-21T00:00:00.000Z" };
	const saved = type === "compaction"
		? { ...metadata, type, summary: "PROJECTED_COMPACTION", firstKeptEntryId: "reset-0", tokensBefore: 1_300 }
		: { ...metadata, type, targetId: "reset-6", replacement: { content: "RESET_ACTIVE edited" } };
	const fixture = fixtureFromEntries([...branch, saved]);
	return { entry: fixture.entries.at(-1)!, entries: fixture.entries, messages: [...fixture.input.messages] };
}

// Pi's retry path saves the response, then omits it with a null context edit.
function omittedAttempt(harness: ReturnType<typeof createHarness>, stopReason: string) {
	const usage = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: stopReason === "stop" ? 50 : 0 };
	const attempt = entry(`attempt-${stopReason}`, assistant(`ATTEMPT_${stopReason}`, usage, stopReason));
	const omission = {
		type: "context_edit", id: `omit-${stopReason}`, timestamp: "2026-09-21T00:00:00.000Z",
		targetId: attempt.id, replacement: null,
	};
	const fixture = fixtureFromEntries([...harness.branch(), attempt, omission]);
	return { attempt, entries: fixture.entries, messages: [...fixture.input.messages] };
}

for (const kind of ["active", "custom-active"] as const) {
	test(`${kind} commits its partial cut across clones and turn completion`, async (t) => {
		const commits = t.mock.method(ContextCutState.prototype, "commit");
		const prepares = t.mock.method(ContextUsageTracker.prototype, "prepare");
		const fixture = integrationFixture(kind);
		const harness = fixtureHarness(fixture);
		const original = fixture.input.messages;
		const first = await emit(harness, "context", { messages: original }) as any;
		const firstSnapshot = commits.mock.calls.at(-1)?.arguments[0];
		assert.equal(firstSnapshot?.frontier.kind, "partialTurn");
		assert.equal(firstSnapshot?.frontier.lastEvicted.historyId, "turn-live-2");
		assert.equal(prepares.mock.calls.at(-1)?.arguments[0], original);
		assert.equal(hasMarker(first.messages, "result-live-2 payload"), false);
		assert.equal(hasMarker(first.messages, "result-live-3 payload"), true);

		const cloned = structuredClone(original);
		const second = await emit(harness, "context", { messages: cloned }) as any;
		assert.ok(commits.mock.calls.at(-1)?.arguments[0], "the cloned call commits a real snapshot");
		assert.equal(prepares.mock.calls.at(-1)?.arguments[0], cloned);
		assert.deepEqual(second.messages, first.messages);
		if (kind === "custom-active") assert.equal(second.messages[1].role, "custom");

		const next = user("NEXT_AFTER_PARTIAL_COMPLETION");
		harness.setBranch([...fixture.entries, entry("next-partial-user", next)]);
		const lastAssistant = [...original].reverse().find((message) => message.role === "assistant");
		await emit(harness, "turn_end", { message: lastAssistant });
		const third = await emit(harness, "context", { messages: structuredClone([...original, next]) }) as any;
		assert.deepEqual(third.messages.slice(0, first.messages.length), first.messages);
		assert.deepEqual(commits.mock.calls.at(-1)?.arguments[0], firstSnapshot);
		assert.equal(hasMarker(third.messages, "result-live-2 payload"), false);
		assert.equal(hasMarker(third.messages, "NEXT_AFTER_PARTIAL_COMPLETION"), true);
		assert.equal(harness.appendCalls(), 0);
		assert.equal(harness.abortCalls(), 0);
	});
}

// A canceled attempt emits its before event but never the matching success event.
const canceledAttempts: Array<SessionBeforeTreeEvent | SessionBeforeForkEvent | SessionBeforeSwitchEvent> = [
	{
		type: "session_before_tree",
		preparation: {
			targetId: "reset-2", oldLeafId: "reset-6", commonAncestorId: "reset-2",
			entriesToSummarize: [], userWantsSummary: false,
		},
		signal: new AbortController().signal,
	},
	{ type: "session_before_fork", entryId: "reset-2", position: "at" },
	{ type: "session_before_switch", reason: "resume", targetSessionFile: "/tmp/paging-canceled-session.jsonl" },
];
for (const event of canceledAttempts) {
	test(`canceled ${event.type} preserves the committed cut and frozen notice`, async (t) => {
		const commits = t.mock.method(ContextCutState.prototype, "commit");
		const { harness, messages } = resetFixture();
		const first = await emit(harness, "context", { messages }) as any;
		const snapshot = structuredClone(commits.mock.calls.at(-1)?.arguments[0]);
		assert.ok(snapshot);
		assert.equal(hasMarker(first.messages, "RESET_A request"), false);
		const notice = structuredClone(first.messages[0]);
		assert.equal(notice.role, "user");
		assert.match(marker(notice), /Context paging notice/);

		// This request would restore RESET_A if the before hook wrongly reset the cut.
		harness.ctx.getSystemPrompt = () => "system";
		assert.equal(await emit(harness, event.type, event), undefined);
		const next = await emit(harness, "context", { messages: structuredClone(messages) }) as any;
		assert.deepEqual(next.messages, first.messages);
		assert.deepEqual(next.messages[0], notice);
		assert.deepEqual(commits.mock.calls.at(-1)?.arguments[0], snapshot);
		assert.equal(hasMarker(next.messages, "RESET_A request"), false);
		assert.equal(harness.abortCalls(), 0);
	});
}

for (const [name, event] of [
	["session_start", { reason: "new" }],
	["session_start", { reason: "resume" }],
	["session_start", { reason: "fork" }],
	["session_tree", {}],
	["session_compact", {}],
] as const) {
	test(`successful ${name} ${"reason" in event ? event.reason : ""} resets the frontier`, async (t) => {
		const commits = t.mock.method(ContextCutState.prototype, "commit");
		const { harness, messages } = resetFixture();
		const first = await emit(harness, "context", { messages }) as any;
		assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
		assert.equal(hasMarker(first.messages, "RESET_A request"), false);
		harness.ctx.getSystemPrompt = () => "system";
		await emit(harness, name, event);
		const next = await emit(harness, "context", { messages: structuredClone(messages) }) as any;
		assert.equal(hasMarker(next.messages, "RESET_A request"), true);
		assert.equal(hasNotice(next.messages), false);
		assert.equal(harness.abortCalls(), 0);
	});
}

test("model switches preserve a committed frontier and still advance for smaller windows", async (t) => {
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const harness = createHarness({ globalSettings: { contextPaging: { tokenBudget: 128_000 } }, projectTrusted: false });
	const messages = ["WINDOW_A", "WINDOW_B", "WINDOW_C"].flatMap((id) => [user(id), assistant(`${id} ${"x".repeat(240_000)}`)]);
	messages.push(user("WINDOW_ACTIVE"));
	harness.setBranch(messages.map((message, index) => entry(`window-${index}`, message)));
	harness.ctx.model.contextWindow = 128_000;
	const initialLarge = await emit(harness, "context", { messages: structuredClone(messages) }) as any;
	assert.equal(hasMarker(initialLarge.messages, "WINDOW_C"), true);
	harness.ctx.model.contextWindow = 48_000;
	await emit(harness, "model_select", { model: harness.ctx.model });
	const small = await emit(harness, "context", { messages }) as any;
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
	assert.equal(hasMarker(small.messages, "WINDOW_C"), false);
	harness.ctx.model.contextWindow = 128_000;
	await emit(harness, "model_select", { model: harness.ctx.model });
	const largeAfterCut = await emit(harness, "context", { messages: structuredClone(messages) }) as any;
	assert.equal(hasMarker(largeAfterCut.messages, "WINDOW_C"), false);
	assert.equal(hasMarker(largeAfterCut.messages, "WINDOW_ACTIVE"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a virtual model without a declared window pages to the configured budget", async () => {
	const harness = createHarness({ globalSettings: { contextPaging: { tokenBudget: 64_000 } }, projectTrusted: false });
	const messages = ["VIRTUAL_A", "VIRTUAL_B", "VIRTUAL_C"].flatMap((id) => [user(id), assistant(`${id} ${"x".repeat(240_000)}`)]);
	messages.push(user("VIRTUAL_ACTIVE"));
	harness.setBranch(messages.map((message, index) => entry(`virtual-${index}`, message)));
	Object.assign(harness.ctx.model, { api: "pi-virtual", contextWindow: 0 });
	const selected = await emit(harness, "context", { messages }) as any;
	assert.equal(harness.abortCalls(), 0);
	assert.deepEqual(harness.notifications.filter((item) => item.level === "error"), []);
	assert.equal(hasMarker(selected.messages, "VIRTUAL_C"), false);
	assert.equal(hasMarker(selected.messages, "VIRTUAL_ACTIVE"), true);
});

test("a physical model with a zero window still aborts the provider call", async () => {
	const harness = createHarness({ globalSettings: { contextPaging: { tokenBudget: 128_000 } }, projectTrusted: false });
	const messages = [user("PHYSICAL_ACTIVE")];
	harness.setBranch(messages.map((message, index) => entry(`physical-${index}`, message)));
	harness.ctx.model.contextWindow = 0;
	await emit(harness, "context", { messages });
	assert.equal(harness.abortCalls(), 1);
	assert.ok(harness.notifications.some((item) => item.level === "error" && /context-window estimate is invalid/.test(item.message)));
});

function routedFixture() {
	const harness = createHarness({ globalSettings: { contextPaging: { tokenBudget: 128_000 } }, projectTrusted: false });
	Object.assign(harness.ctx.model, { api: "pi-virtual", provider: "router", id: "auto", contextWindow: 128_000 });
	harness.addModel({ provider: "lab", id: "large", contextWindow: 128_000 });
	harness.addModel({ provider: "lab", id: "small", contextWindow: 64_000 });
	const messages = ["ROUTE_A", "ROUTE_B", "ROUTE_C"].flatMap((id) => [user(id), assistant(`${id} ${"x".repeat(240_000)}`)]);
	messages.push(user("ROUTE_ACTIVE"));
	harness.setBranch(messages.map((message, index) => entry(`route-${index}`, message)));
	// Pi emits turn_start before every request, then calls route() in prepareRequest.
	const start = async () => { await emit(harness, "turn_start", { type: "turn_start" }); };
	const report = (route: unknown) => { harness.emitEvent("context-paging:route", route); };
	const page = async () => await emit(harness, "context", { messages: structuredClone(messages) }) as any;
	const request = async (route?: unknown) => {
		await start();
		if (route !== undefined) report(route);
		return await page();
	};
	return { harness, request, start, report, page };
}

test("a reported route sets the window for that request, in both size directions", async () => {
	const { harness, request } = routedFixture();
	const large = await request({ version: 1, provider: "lab", id: "large" });
	assert.equal(hasMarker(large.messages, "ROUTE_C"), true);
	const small = await request({ version: 1, provider: "lab", id: "small" });
	assert.equal(hasMarker(small.messages, "ROUTE_C"), false);
	assert.equal(hasMarker(small.messages, "ROUTE_ACTIVE"), true);
	const largeAgain = await request({ version: 1, provider: "lab", id: "large" });
	assert.equal(hasMarker(largeAgain.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a route report applies to one request only", async () => {
	const { harness, request } = routedFixture();
	harness.ctx.model.contextWindow = 0;
	const small = await request({ version: 1, provider: "lab", id: "small" });
	assert.equal(hasMarker(small.messages, "ROUTE_C"), false);
	const unreported = await request();
	assert.equal(hasMarker(unreported.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("route reports are ignored for physical models and unknown payloads", async () => {
	const { harness, request } = routedFixture();
	for (const route of [{ version: 2, provider: "lab", id: "small" }, { version: 1, provider: "lab" }, "lab/small"]) {
		const selected = await request(route);
		assert.equal(hasMarker(selected.messages, "ROUTE_C"), true);
	}
	Object.assign(harness.ctx.model, { api: "lab-api", provider: "lab", id: "large" });
	const physical = await request({ version: 1, provider: "lab", id: "small" });
	assert.equal(hasMarker(physical.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a report from a request that ended before paging does not reach the next request", async () => {
	const { harness, start, report, page } = routedFixture();
	await start();
	report({ version: 1, provider: "lab", id: "small" });
	// Routing failed after the report: Pi ends the run with an error response, never calling context.
	const failure = { ...assistant(""), stopReason: "error", errorMessage: "routing failed" };
	await emit(harness, "message_end", { type: "message_end", message: failure });
	await emit(harness, "agent_end", { type: "agent_end", messages: [failure] });
	Object.assign(harness.ctx.model, { provider: "router", id: "other", contextWindow: 0 });
	await start();
	const unreported = await page();
	assert.equal(hasMarker(unreported.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a report only applies under the virtual selection it was made for", async () => {
	const { harness, start, report, page } = routedFixture();
	await start();
	report({ version: 1, provider: "lab", id: "small" });
	Object.assign(harness.ctx.model, { provider: "router", id: "other", contextWindow: 0 });
	const other = await page();
	assert.equal(hasMarker(other.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a report made outside a request is ignored", async () => {
	const { harness, start, report, page } = routedFixture();
	report({ version: 1, provider: "lab", id: "small" });
	await start();
	const early = await page();
	assert.equal(hasMarker(early.messages, "ROUTE_C"), true);
	await start();
	await emit(harness, "model_select", { type: "model_select", model: harness.ctx.model });
	report({ version: 1, provider: "lab", id: "small" });
	const afterSwitch = await page();
	assert.equal(hasMarker(afterSwitch.messages, "ROUTE_C"), true);
	assert.equal(harness.abortCalls(), 0);
});

test("a change of routed model keeps a queued rotation", async () => {
	const { harness, request } = routedFixture();
	await request({ version: 1, provider: "lab", id: "large" });
	await runPagingCommand(harness, "rotate");
	await request({ version: 1, provider: "lab", id: "small" });
	assert.match(harness.notifications.at(-1)!.message, /rotated to [\d,]+ tokens|skipped the rotation/);
	assert.equal(harness.abortCalls(), 0);
});

test("a reported route that cannot be resolved aborts the provider call", async () => {
	const { harness, request } = routedFixture();
	harness.addModel({ provider: "lab", id: "broken", contextWindow: 0 });
	await request({ version: 1, provider: "lab", id: "missing" });
	assert.equal(harness.abortCalls(), 1);
	assert.ok(harness.notifications.some((item) => item.level === "error" && /lab\/missing/.test(item.message)));
	await request({ version: 1, provider: "lab", id: "broken" });
	assert.equal(harness.abortCalls(), 2);
	assert.ok(harness.notifications.some((item) => item.level === "error" && /context-window estimate is invalid/.test(item.message)));
});

test("a fresh extension has no prior frontier", async (t) => {
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const old = resetFixture();
	const selected = await emit(old.harness, "context", { messages: old.messages }) as any;
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
	assert.equal(hasMarker(selected.messages, "RESET_A request"), false);
	const fresh = resetFixture();
	fresh.harness.ctx.getSystemPrompt = () => "system";
	const restarted = await emit(fresh.harness, "context", { messages: fresh.messages }) as any;
	assert.equal(hasMarker(restarted.messages, "RESET_A request"), true);
	assert.equal(hasNotice(restarted.messages), false);
});

for (const type of ["context_edit", "compaction"] as const) {
	test(`a new projected ${type} invalidates once and freezes the rebuilt notice`, async (t) => {
		const resets = t.mock.method(ContextCutState.prototype, "reset");
		const commits = t.mock.method(ContextCutState.prototype, "commit");
		const { harness, messages } = resetFixture();
		await emit(harness, "context", { messages });
		assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
		const invalidation = projectedInvalidation(harness, type, `new-${type}`);
		harness.setBranch(invalidation.entries);
		const projected = invalidation.messages;
		harness.setProjectedMessages(projected);
		const resetCount = resets.mock.calls.length;
		const first = await emit(harness, "context", { messages: projected }) as any;
		assert.equal(resets.mock.calls.length, resetCount + 1);
		assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
		if (type === "context_edit") assert.equal(hasMarker(first.messages, "RESET_ACTIVE edited"), true);
		const second = await emit(harness, "context", { messages: structuredClone(projected) }) as any;
		assert.equal(resets.mock.calls.length, resetCount + 1);
		assert.deepEqual(second.messages, first.messages);
		assert.equal(harness.abortCalls(), 0);
	});
}

for (const [stopReason, resetsCut] of [["error", false], ["aborted", false], ["stop", true]] as const) {
	test(`an omitted ${stopReason} response ${resetsCut ? "resets" : "keeps"} the frontier`, async (t) => {
		const resets = t.mock.method(ContextCutState.prototype, "reset");
		const prepares = t.mock.method(ContextUsageTracker.prototype, "prepare");
		const { harness, messages } = resetFixture();
		await emit(harness, "context", { messages });
		const response = assistant("RESET_MEASURED_RESPONSE", { totalTokens: 50 });
		const next = user("RESET_NEXT");
		harness.setBranch([...harness.branch(), entry("reset-response", response), entry("reset-next", next)]);
		await emit(harness, "turn_end", { message: response });
		harness.setContextUsage({ tokens: statusTokens(50, [next]) });
		const anchored = await emit(harness, "context", { messages: [...messages, response, next] }) as any;
		assert.equal(typeof prepares.mock.calls.at(-1)?.result, "number");
		assert.equal(hasMarker(anchored.messages, "RESET_A request"), false);
		const resetCount = resets.mock.calls.length;
		const omission = omittedAttempt(harness, stopReason);
		harness.setBranch(omission.entries.slice(0, -1));
		await emit(harness, "turn_end", { message: omission.attempt.message });
		harness.setBranch(omission.entries);
		harness.setProjectedMessages(omission.messages);
		// After any edit, Pi's status estimates the whole projection until the next measured response.
		harness.setContextUsage({ tokens: 1_000_000 });
		// This retry would restore RESET_A if the omission reset the cut.
		harness.ctx.getSystemPrompt = () => "system";
		const retry = await emit(harness, "context", { messages: omission.messages }) as any;
		assert.equal(prepares.mock.calls.at(-1)?.result, undefined);
		assert.equal(resets.mock.calls.length, resetCount + (resetsCut ? 1 : 0));
		assert.equal(hasMarker(retry.messages, "RESET_A request"), resetsCut);
		if (!resetsCut) assert.deepEqual(retry.messages, anchored.messages);
		assert.equal(harness.abortCalls(), 0);
	});
}

for (const order of ["event-first", "entry-first"] as const) {
	test(`${order} compaction signals cannot clear the rebuilt frontier twice`, async (t) => {
		const resets = t.mock.method(ContextCutState.prototype, "reset");
		const commits = t.mock.method(ContextCutState.prototype, "commit");
		const { harness, messages } = resetFixture();
		await emit(harness, "context", { messages });
		const compaction = projectedInvalidation(harness, "compaction", "compact-once");
		const compactionEntry = compaction.entry;
		const projected = compaction.messages;
		harness.setProjectedMessages(projected);
		if (order === "event-first") await emit(harness, "session_compact", { compactionEntry });
		else harness.setBranch(compaction.entries);
		const first = await emit(harness, "context", { messages: projected }) as any;
		assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
		const afterFirst = resets.mock.calls.length;
		harness.ctx.getSystemPrompt = () => "system";
		if (order === "event-first") harness.setBranch(compaction.entries);
		else await emit(harness, "session_compact", { compactionEntry });
		const second = await emit(harness, "context", { messages: structuredClone(projected) }) as any;
		assert.equal(resets.mock.calls.length, afterFirst);
		assert.deepEqual(second.messages, first.messages);
		assert.equal(hasMarker(second.messages, "RESET_A request"), false);
		harness.ctx.getSystemPrompt = () => "s".repeat(2_000);
		const newer = projectedInvalidation(harness, "compaction", "compact-twice");
		harness.setBranch(newer.entries);
		harness.setProjectedMessages(newer.messages);
		await emit(harness, "session_compact", { compactionEntry: newer.entry });
		assert.equal(resets.mock.calls.length, afterFirst + 1);
		const afterNewer = await emit(harness, "context", { messages: newer.messages }) as any;
		assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
		assert.equal(resets.mock.calls.length, afterFirst + 1);
		assert.equal(hasMarker(afterNewer.messages, "RESET_A request"), false);
		assert.equal(harness.abortCalls(), 0);
	});
}

test("canceled compaction accounting fallback does not reset the cut", async (t) => {
	const prepares = t.mock.method(ContextUsageTracker.prototype, "prepare");
	const { harness, messages } = resetFixture();
	const first = await emit(harness, "context", { messages }) as any;
	const response = assistant("RESET_MEASURED_RESPONSE", { totalTokens: 50 });
	const next = user("RESET_NEXT");
	harness.setBranch([...harness.branch(), entry("reset-response", response), entry("reset-next", next)]);
	await emit(harness, "turn_end", { message: response });
	harness.setContextUsage({ tokens: statusTokens(50, [next]) });
	harness.ctx.getSystemPrompt = () => "system";
	const incoming = [...messages, response, next];
	const anchored = await emit(harness, "context", { messages: incoming }) as any;
	assert.equal(typeof prepares.mock.calls.at(-1)?.result, "number");
	assert.deepEqual(anchored.messages.slice(0, first.messages.length), first.messages);
	assert.deepEqual(await emit(harness, "session_before_compact", { reason: "threshold" }), { cancel: true });
	const canceled = await emit(harness, "context", { messages: structuredClone(incoming) }) as any;
	assert.deepEqual(canceled.messages, anchored.messages);
	await emit(harness, "session_before_compact", { reason: "manual" });
	const fallback = await emit(harness, "context", { messages: structuredClone(incoming) }) as any;
	assert.equal(prepares.mock.calls.at(-1)?.result, undefined);
	assert.deepEqual(fallback.messages, anchored.messages);
	assert.equal(hasMarker(fallback.messages, "RESET_A request"), false);
	assert.equal(harness.abortCalls(), 0);
});

test("a failed selection never commits a candidate frontier", async (t) => {
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const fixture = integrationFixture("active");
	const harness = fixtureHarness(fixture);
	const first = await emit(harness, "context", { messages: fixture.input.messages }) as any;
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
	const before = commits.mock.calls.length;
	const malformed = [result("missing-call", "INVALID_ORIGINAL_EXCHANGE"), ...fixture.input.messages];
	const failed = await emit(harness, "context", { messages: malformed }) as any;
	assert.equal(failed.messages, malformed);
	assert.equal(commits.mock.calls.length, before);
	assert.equal(harness.abortCalls(), 1);
	const retry = await emit(harness, "context", { messages: structuredClone(fixture.input.messages) }) as any;
	assert.deepEqual(retry.messages, first.messages);
	assert.equal(harness.appendCalls(), 0);
});

test("warns once for an inherited high target across calls and model switches", async (t) => {
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const settings = {
		globalSettings: { contextPaging: { tokenBudget: 128_000, trimToTokens: 80_000 } },
		projectSettings: { contextPaging: { tokenBudget: 64_000 } }, projectTrusted: true,
	};
	const fixture = integrationFixture("completed");
	const harness = createHarness(settings);
	harness.setBranch(fixture.entries);
	const first = await emit(harness, "context", { messages: fixture.input.messages }) as any;
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
	const second = await emit(harness, "context", { messages: structuredClone(fixture.input.messages) }) as any;
	assert.deepEqual(second.messages, first.messages);
	harness.ctx.model.contextWindow = 128_000;
	await emit(harness, "model_select", { model: harness.ctx.model });
	await emit(harness, "context", { messages: fixture.input.messages });
	const warnings = harness.notifications.filter(({ message }) => /tokenBudget.*trimToTokens|trimToTokens.*tokenBudget/.test(message));
	assert.equal(warnings.length, 1);
	assert.match(warnings[0]!.message, /64[,_]?000/);
	assert.match(warnings[0]!.message, /80[,_]?000/);
	assert.match(warnings[0]!.message, /headroom|room between cuts/);
	const fresh = createHarness(settings);
	await emit(fresh, "context", { messages: [user("NEW_INSTANCE")] });
	assert.equal(fresh.notifications.filter(({ message }) => /trimToTokens/.test(message)).length, 1);
	assert.equal(harness.abortCalls(), 0);
});

test("deduplicates warnings when settings reload A, B, then A", async () => {
	const previousHome = process.env.HOME;
	const home = await mkdtemp(join(tmpdir(), "context-paging-warning-settings-"));
	try {
		process.env.HOME = home;
		const agentDirectory = join(home, ".pi", "agent");
		await mkdir(agentDirectory, { recursive: true });
		const harness = createHarness(null);
		for (const [tokenBudget, trimToTokens, expected] of [[64_000, 80_000, 1], [48_000, 60_000, 2], [64_000, 80_000, 2]]) {
			await writeFile(join(agentDirectory, "settings.json"), JSON.stringify({ contextPaging: { tokenBudget, trimToTokens } }));
			await emit(harness, "session_start", { reason: "reload" });
			await emit(harness, "context", { messages: [user("RELOADED_REQUEST")] });
			assert.equal(harness.notifications.filter(({ message }) => /trimToTokens/.test(message)).length, expected);
		}
	} finally {
		if (previousHome === undefined) delete process.env.HOME;
		else process.env.HOME = previousHome;
		await rm(home, { recursive: true, force: true });
	}
});

test("implicit budget-one targets do not warn and disabled high targets remain inert", async () => {
	const implicit = createHarness({ globalSettings: { contextPaging: { tokenBudget: 1 } }, projectTrusted: false });
	implicit.ctx.getSystemPrompt = () => "";
	implicit.setActiveTools([]);
	implicit.setBranch([]);
	await emit(implicit, "context", { messages: [] });
	assert.equal(implicit.notifications.length, 0);
	assert.equal(implicit.abortCalls(), 0);
	const disabled = createHarness({ globalSettings: { contextPaging: { enabled: false, tokenBudget: 64_000, trimToTokens: 80_000 } }, projectTrusted: false });
	await emit(disabled, "session_start", { reason: "new" });
	assert.equal(await emit(disabled, "context", { messages: [user("UNCHANGED_DISABLED")] }), undefined);
	assert.equal(disabled.notifications.length, 0);
	assert.equal(disabled.abortCalls(), 0);
});

test("records the raw-provenance fallback output and re-establishes accounting safely", async (t) => {
	const records = t.mock.method(ContextUsageTracker.prototype, "recordSelection");
	const prepares = t.mock.method(ContextUsageTracker.prototype, "prepare");
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const fixture = integrationFixture("completed");
	const harness = fixtureHarness(fixture);
	const first = await emit(harness, "context", { messages: fixture.input.messages }) as any;
	assert.equal(hasMarker(first.messages, "turn-old-B payload"), false);
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);
	harness.setBranchError(new Error("UNAVAILABLE_RAW_PROVENANCE"));
	const before = records.mock.calls.length;
	const fallback = await emit(harness, "context", { messages: fixture.input.messages }) as any;
	assert.equal(hasMarker(fallback.messages, "turn-old-B payload"), true, "fallback cuts toward budget, not target");
	assert.equal(records.mock.calls.length, before + 1);
	assert.equal(records.mock.calls.at(-1)?.arguments[0], fallback.messages);
	assert.deepEqual(records.mock.calls.at(-1)?.arguments[2], [], "unavailable canonical provenance is never invented");
	assert.equal(commits.mock.calls.at(-1)?.arguments[0], undefined);

	const response = assistant("FALLBACK_RESPONSE", { totalTokens: 50 });
	await emit(harness, "turn_end", { message: response });
	const next = user("AFTER_RAW_RECOVERY");
	harness.setBranch([...fixture.entries, entry("fallback-response", response), entry("after-fallback", next)]);
	harness.setContextUsage({ tokens: statusTokens(50, [next]) });
	const recovered = await emit(harness, "context", { messages: [...fixture.input.messages, response, next] }) as any;
	assert.equal(prepares.mock.calls.at(-1)?.result, undefined, "the failed projection cannot leave a mismatched measured anchor");
	assert.equal(hasMarker(recovered.messages, "turn-old-B payload"), false);
	assert.ok(commits.mock.calls.at(-1)?.arguments[0]);

	const measuredResponse = assistant("MEASURED_RECOVERED_RESPONSE", { totalTokens: 50 });
	const measuredNext = user("MEASURED_NEXT");
	harness.setBranch([...harness.branch(), entry("measured-response", measuredResponse), entry("measured-next", measuredNext)]);
	await emit(harness, "turn_end", { message: measuredResponse });
	harness.setContextUsage({ tokens: statusTokens(50, [measuredNext]) });
	await emit(harness, "context", { messages: [...fixture.input.messages, response, next, measuredResponse, measuredNext] });
	assert.equal(typeof prepares.mock.calls.at(-1)?.result, "number");
	assert.equal(harness.abortCalls(), 0);
});

test("a filtered remembered exchange clears fallback state and can rebuild the same key", async (t) => {
	const records = t.mock.method(ContextUsageTracker.prototype, "recordSelection");
	const commits = t.mock.method(ContextCutState.prototype, "commit");
	const preparations = t.mock.method(ContextCutState.prototype, "prepare");
	const fixture = integrationFixture("active");
	const harness = fixtureHarness(fixture);
	await emit(harness, "context", { messages: fixture.input.messages });
	const first = commits.mock.calls.at(-1)?.arguments[0];
	assert.ok(first);
	const filtered = fixture.input.messages.filter((message: any) => message.toolCallId !== "call-live-2"
		&& !message.content?.some?.((block: any) => block.type === "toolCall" && block.id === "call-live-2"));
	const fallback = await emit(harness, "context", { messages: filtered }) as any;
	assert.equal(hasMarker(fallback.messages, "result-live-1 payload"), true);
	assert.equal(records.mock.calls.at(-1)?.arguments[0], fallback.messages);
	assert.equal(commits.mock.calls.at(-1)?.arguments[0], undefined);
	const rebuilt = await emit(harness, "context", { messages: structuredClone(fixture.input.messages) }) as any;
	assert.equal(preparations.mock.calls.at(-1)?.result, undefined);
	assert.deepEqual(commits.mock.calls.at(-1)?.arguments[0]?.frontier, first.frontier);
	assert.equal(hasMarker(rebuilt.messages, "result-live-1 payload"), false);
	assert.equal(harness.abortCalls(), 0);
});

test("reuses projected prefix items across context requests after a restore", async () => {
	const harness = createHarness({ globalSettings: { contextPaging: { enabled: true } }, projectTrusted: false });
	const first = user("PREFIX_AS_PROJECTED");
	const reply = assistant("FIRST_REPLY");
	harness.setBranch([entry("user-1", first), entry("assistant-1", reply)]);
	await emit(harness, "session_start", { reason: "startup" });
	await emit(harness, "context", { messages: [first, reply] });

	// Same id with new text: a full rebuild would project it, prefix reuse keeps the earlier item.
	const swapped = user("PREFIX_REBUILT");
	const next = user("NEXT_REQUEST");
	harness.setBranch([entry("user-1", swapped), entry("assistant-1", reply), entry("user-2", next)]);
	await emit(harness, "context", { messages: [swapped, reply, next] });

	const load = harness.tools.find((tool) => tool.name === "load_history");
	const loaded = await load.execute("call", { historyIds: ["user-1", "user-2"] }, undefined, undefined, harness.ctx);
	const text = loaded.content.map((block: any) => block.text).join("");
	assert.match(text, /PREFIX_AS_PROJECTED/);
	assert.doesNotMatch(text, /PREFIX_REBUILT/);
	assert.match(text, /NEXT_REQUEST/, "appended entries are still projected");
});

test("uses 2.5 chars/token on Claude and exposes the queued low-trim estimate", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, tokenBudget: 128_000, trimToTokens: 40_000 } },
		projectTrusted: false,
	});
	Object.assign(harness.ctx.model, { provider: "claude-bridge", id: "claude-opus-4-7", contextWindow: 200_000 });
	// 3 turns of ~60k chars each (~15k tokens at 4 chars/token = 45k total, ~24k tokens at 2.5 chars/token = 72k total).
	// Under 4 chars/token, rotating to 40k would evict 1 turn (~30k left); under Claude's 2.5, it must evict 2 turns.
	const turns = ["TURN_1", "TURN_2", "TURN_3"].flatMap((label, idx) => {
		const req = user(`${label}_REQ ${"x".repeat(30_000)}`);
		const ans = assistant(`${label}_ANS ${"y".repeat(30_000)}`);
		return [entry(`u-${idx}`, req), entry(`a-${idx}`, ans)];
	});
	harness.setBranch(turns);
	await emit(harness, "session_start", { reason: "startup" });

	let changed = 0;
	harness.events.on("context-paging:changed", () => { changed++; });
	const beforeRotate: { ctx: unknown; tokens?: number } = { ctx: harness.ctx };
	harness.events.emit("context-paging:estimate", beforeRotate);
	assert.equal(beforeRotate.tokens, undefined);

	await runPagingCommand(harness, "rotate");
	assert.equal(changed, 1);
	const estimated: { ctx: unknown; tokens?: number } = { ctx: harness.ctx };
	harness.events.emit("context-paging:estimate", estimated);
	assert.equal(typeof estimated.tokens, "number");
	assert.ok(estimated.tokens! <= 40_000, `expected Claude low-trim estimate <= 40000, got ${estimated.tokens}`);

	const next = user("hi");
	harness.setBranch([...turns, entry("u-next", next)]);
	const selected = await emit(harness, "context", {
		messages: [...turns.map((item) => item.message), next],
	}) as any;
	assert.equal(hasMarker(selected.messages, "TURN_1_REQ"), false);
	assert.equal(hasMarker(selected.messages, "TURN_2_REQ"), false);
	assert.equal(hasMarker(selected.messages, "TURN_3_REQ"), true);

	// While the rotated request is in flight, the estimate matches what selection sent (within the 2-token "hi").
	const inFlight: { ctx: unknown; tokens?: number } = { ctx: harness.ctx };
	harness.events.emit("context-paging:estimate", inFlight);
	assert.ok(inFlight.tokens !== undefined && Math.abs(inFlight.tokens - estimated.tokens!) <= 2);

	// Once turn_end finishes, the in-flight estimate clears and notifies the footer to show reported usage.
	await emit(harness, "turn_end", {
		message: assistant("done", { input: 10, output: 5, cacheRead: 25_000, cacheWrite: 0, totalTokens: 25_015 }),
	});
	assert.equal(changed, 2);
	const afterTurn: { ctx: unknown; tokens?: number } = { ctx: harness.ctx };
	harness.events.emit("context-paging:estimate", afterTurn);
	assert.equal(afterTurn.tokens, undefined);
});

test("pages each model against its own model budget", async () => {
	const harness = createHarness({
		globalSettings: { contextPaging: { enabled: true, modelOverrides: { "small/model": { tokenBudget: 300 } } } },
		projectTrusted: false,
	});
	const old = user(`OLD ${"x".repeat(2_000)}`);
	const actual = user("ACTUAL");
	const selectFor = async (provider: string) => {
		const model = { provider, id: "model", contextWindow: 64_000 };
		harness.ctx.model = model;
		await emit(harness, "model_select", { model });
		harness.setBranch([entry("old", old), entry("actual", actual)]);
		return (await emit(harness, "context", { messages: [old, actual] }) as any).messages;
	};
	assert.equal(hasMarker(await selectFor("large"), "OLD"), true);
	assert.equal(hasMarker(await selectFor("small"), "OLD"), false);
	// A model switch keeps the cut, so back on the larger budget OLD is not re-sent onto a cold cache.
	assert.equal(hasMarker(await selectFor("large"), "OLD"), false);
});

test("names a model override in status only when it sets enabled", async () => {
	const harness = createHarness({
		globalSettings: {
			contextPaging: { modelOverrides: { "a/budget": { tokenBudget: 300 }, "a/off": { enabled: false } } },
		},
		projectTrusted: false,
	});
	for (const id of ["budget", "off"]) {
		const model = { provider: "a", id, contextWindow: 64_000 };
		harness.ctx.model = model;
		await emit(harness, "model_select", { model });
		await runPagingCommand(harness, "status");
	}
	assert.deepEqual(harness.notifications.slice(-2).map((item) => item.message), [
		"Context paging is enabled for this session.",
		"Context paging is disabled for a/off by its model override.",
	]);
});

test("warns at session start about model overrides that do not apply", async () => {
	const harness = createHarness({
		globalSettings: {
			contextPaging: {
				modelOverrides: {
					"a/known": { enabled: false },
					"openrouter/deep/seek": { enabled: false },
					"a/typo": { enabled: false },
					"a/bad": { enabled: "no" },
				},
			},
		},
		projectTrusted: false,
	});
	for (const [provider, id] of [["a", "known"], ["openrouter", "deep/seek"], ["a", "bad"]]) {
		harness.addModel({ provider: provider!, id: id!, contextWindow: 64_000 });
	}
	await emit(harness, "session_start", { reason: "startup" });
	const warnings = harness.notifications.filter((item) => item.level === "warning");
	assert.deepEqual(warnings.map((item) => item.message), [
		"Context paging found problems in these settings:\n"
			+ '- global contextPaging.modelOverrides["a/bad"].enabled must be true or false.\n'
			+ '- contextPaging.modelOverrides["a/typo"] matches no model Pi knows at session start.',
	]);
});

function modelOverrideFixture(override: Record<string, unknown>, contextPaging: Record<string, unknown> = { tokenBudget: 1_000 }) {
	const fixture = resetFixture();
	const model = { provider: "p", id: "m", contextWindow: 64_000 };
	fixture.harness.ctx.model = model as any;
	return { ...fixture, model, harness: createHarness({
		globalSettings: { contextPaging: { enabled: true, ...contextPaging, modelOverrides: { "p/m": override } } }, projectTrusted: false,
	}) };
}

async function selectModel(harness: ReturnType<typeof createHarness>, model: object) {
	harness.ctx.model = model as any;
	await emit(harness, "model_select", { model });
}

test("rotate accepts a target between the top-level budget and the model budget", async () => {
	const { harness, model } = modelOverrideFixture({ tokenBudget: 2_000 });
	await selectModel(harness, model);
	await runPagingCommand(harness, "rotate 1500");
	assert.equal(harness.notifications.at(-1)!.level, "info");
	assert.match(harness.notifications.at(-1)!.message, /rotate to 1,500 tokens/);
});

test("rotate trims to the model target when no target is given", async () => {
	const fixture = modelOverrideFixture({ trimToTokens: 200 });
	const { harness, model, messages } = fixture;
	harness.setBranch(messages.map((message, index) => entry(`reset-${index}`, message)));
	harness.ctx.getSystemPrompt = () => "system";
	await selectModel(harness, model);
	await runPagingCommand(harness, "rotate");
	const rotated = await emit(harness, "context", { messages }) as any;
	assert.equal(hasMarker(rotated.messages, "RESET_C request"), false, "the top-level 625-token target would keep RESET_C");
});

test("the headroom warning names the active model's budget and target", async () => {
	const { harness, model, messages } = modelOverrideFixture(
		{ tokenBudget: 1_000, trimToTokens: 1_000 }, { tokenBudget: 128_000, trimToTokens: 80_000 },
	);
	harness.setBranch(messages.map((message, index) => entry(`reset-${index}`, message)));
	await selectModel(harness, model);
	await emit(harness, "context", { messages });
	assert.deepEqual(harness.notifications.filter((item) => item.level === "warning").map((item) => item.message), [
		"Context paging tokenBudget=1000, trimToTokens=1000 leaves no headroom. A smaller trimToTokens restores room between cuts.",
	]);
});
