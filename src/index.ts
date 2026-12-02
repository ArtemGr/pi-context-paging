import { readFile } from "node:fs/promises";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext, SessionEntry } from "@earendil-works/pi-coding-agent";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import {
	contextTokenLimits,
	modelCharsPerToken,
	residentTokenEstimate,
	selectContext,
	type ContextSelection,
	type ResidentToolDefinition,
} from "./context-policy.ts";
import { ContextUsageTracker } from "./context-usage.ts";
import { ContextCutState } from "./context-cut.ts";
import { isInterruptedAssistantMessage, projectActiveBranchIncremental, type HistoryItem, type ProjectionWatermark } from "./history.ts";
import { historyItemKeyResolver, MessageCostCache } from "./context-costs.ts";
import { isRecoverableHistoryItem } from "./recovery-content.ts";
import { HistoryNavigator } from "./navigator.ts";
import { registerContextPagingTools, type HistorySnapshot } from "./tools.ts";
import { contextPagingStats, reportedInputTokens, type InputTokenCount } from "./stats.ts";

import {
	resolveContextPagingSettings,
	type ContextPagingSettingsSources,
	type ResolvedContextPagingSettings,
} from "./settings.ts";

export { resolveContextPagingSettings } from "./settings.ts";
export type { ContextPagingSettingsSources, ResolvedContextPagingSettings } from "./settings.ts";

async function readJsonSettings(path: string): Promise<unknown> {
	try {
		return JSON.parse(await readFile(path, "utf8"));
	} catch (error) {
		if ((error as { code?: unknown }).code === "ENOENT") return undefined;
		throw error;
	}
}

async function loadSettings(ctx: ExtensionContext): Promise<ContextPagingSettingsSources> {
	const codingAgent = await import("@earendil-works/pi-coding-agent") as {
		CONFIG_DIR_NAME?: string;
		getAgentDir?: () => string;
	};
	const projectTrusted = ctx.isProjectTrusted();
	const configDirectory = codingAgent.CONFIG_DIR_NAME ?? ".pi";
	const agentDirectory = codingAgent.getAgentDir?.() ?? join(process.env.HOME ?? "", ".pi", "agent");
	return {
		globalSettings: await readJsonSettings(join(agentDirectory, "settings.json")),
		projectSettings: projectTrusted
			? await readJsonSettings(join(ctx.cwd, configDirectory, "settings.json"))
			: undefined,
		projectTrusted,
	};
}

function errorMessage(error: unknown): string {
	return error instanceof Error ? error.message : String(error);
}

function activeResidentTools(pi: ExtensionAPI): ResidentToolDefinition[] {
	const activeNames = new Set(pi.getActiveTools());
	return pi.getAllTools()
		.filter((tool) => activeNames.has(tool.name))
		.map(({ name, description, parameters }) => ({ name, description, parameters }));
}

function persistentSessionMessages(ctx: ExtensionContext): AgentMessage[] {
	return ctx.sessionManager.buildSessionProjection().messages;
}

type BranchEdits = { invalidating: string[]; omittedFailures: string[] };
type RotateCommand = { kind: "none" } | { kind: "invalid" } | { kind: "rotate"; trimToTokens?: number };

const COMMAND_USAGE = "Usage: /context-paging [on|off|rotate [tokens]|status|stats]";

function parseRotateCommand(action: string): RotateCommand {
	const parts = action.split(/\s+/u);
	if (parts[0] !== "rotate") return { kind: "none" };
	if (parts.length === 1) return { kind: "rotate" };
	if (parts.length > 2 || !/^[1-9]\d*$/u.test(parts[1]!)) return { kind: "invalid" };
	const trimToTokens = Number(parts[1]!);
	return Number.isSafeInteger(trimToTokens) ? { kind: "rotate", trimToTokens } : { kind: "invalid" };
}

/** Reports what a consumed rotation did, because the queue notice cannot know whether the cut will move. */
function rotationOutcome(selection: ContextSelection, targetTokens: number): { message: string; level: "info" | "warning" } {
	if (selection.advanced) {
		const tokens = selection.estimatedTokens.toLocaleString("en-US");
		return { message: `Context paging rotated to ${tokens} tokens.`, level: "info" };
	}
	// An unmoved cut above the target means only the active request or a protected exchange remains.
	const reason = selection.cutFallbackReason ?? (selection.estimatedTokens > targetTokens
		? "nothing older can be evicted" : "context is already below the rotation target");
	return { message: `Context paging skipped the rotation: ${reason}.`, level: "warning" };
}

/** Separates history-changing edits from Pi retry edits that omit failed responses no request sent. */
function branchEdits(branch: readonly SessionEntry[]): BranchEdits {
	const failedResponseIds = new Set(branch
		.filter((entry) => entry.type === "message" && entry.message.role === "assistant"
			&& isInterruptedAssistantMessage(entry.message))
		.map((entry) => entry.id));
	const edits: BranchEdits = { invalidating: [], omittedFailures: [] };
	for (const entry of branch) {
		if (entry.type === "compaction") edits.invalidating.push(entry.id);
		else if (entry.type !== "context_edit") continue;
		else if (entry.replacement === null && failedResponseIds.has(entry.targetId)) edits.omittedFailures.push(entry.id);
		else edits.invalidating.push(entry.id);
	}
	return edits;
}

/** Registers context paging lifecycle hooks and the four recovery tools. */
export default function contextPagingExtension(
	pi: ExtensionAPI,
	settingsSources?: ContextPagingSettingsSources,
): void {
	let resolvedSettings: ResolvedContextPagingSettings = settingsSources
		? resolveContextPagingSettings(settingsSources)
		: resolveContextPagingSettings({ globalSettings: { contextPaging: { enabled: false } }, projectTrusted: false });
	let sessionEnabled: boolean | undefined;
	const isEnabled = () => sessionEnabled ?? resolvedSettings.enabled;
	const publishStatus = (ctx: ExtensionContext) => {
		if (ctx.hasUI) ctx.ui.setStatus("context-paging", isEnabled() ? "paging on" : "paging off");
	};
	let allItems: HistoryItem[] = [];
	const navigator = new HistoryNavigator();
	const messageCosts = new MessageCostCache();
	const usageTracker = new ContextUsageTracker(messageCosts);
	const cutState = new ContextCutState();
	let projectionWatermark: ProjectionWatermark | undefined;
	let latestInput: InputTokenCount | undefined;
	let inFlightPagedTokens: number | undefined;
	let pendingRotation: { trimToTokens?: number } | undefined;
	const warnedSettingPairs = new Set<string>();
	const resetModelAccounting = () => {
		usageTracker.clear();
		latestInput = undefined;
		inFlightPagedTokens = undefined;
	};
	// messageCosts and projectionWatermark hold model-independent estimates and projections, so they reset here only.
	const resetPagingState = () => {
		resetModelAccounting();
		cutState.reset();
		messageCosts.clear();
		projectionWatermark = undefined;
		pendingRotation = undefined;
	};
	const warnAboutTrimTarget = (ctx: ExtensionContext) => {
		const { tokenBudget, trimToTokens, trimToTokensExplicit } = resolvedSettings;
		if (!isEnabled() || !trimToTokensExplicit || trimToTokens < tokenBudget) return;
		const pair = `${tokenBudget}:${trimToTokens}`;
		if (warnedSettingPairs.has(pair)) return;
		warnedSettingPairs.add(pair);
		ctx.ui.notify(`Context paging tokenBudget=${tokenBudget}, trimToTokens=${trimToTokens} leaves no headroom. A smaller trimToTokens restores room between cuts.`, "warning");
	};
	let visibleHistoryIds: string[] = [];
	let invalidatingBranchEntries = new Set<string>();
	let omittedFailureEntries = new Set<string>();
	let canonicalSessionMessages: AgentMessage[] | undefined;
	let restoredInterruptedEntryIds = new Set<string>();
	const refresh = (ctx: ExtensionContext, restoring = false): HistoryItem[] => {
		if (restoring) restoredInterruptedEntryIds = new Set();
		const branch = ctx.sessionManager.getBranch();
		const edits = branchEdits(branch);
		if (edits.invalidating.some((id) => !invalidatingBranchEntries.has(id))) resetPagingState();
		// The omitted response was never sent, so the cut stands. Pi's usage status estimates
		// the whole projection after any edit until the next measured response, so drop the anchor.
		else if (edits.omittedFailures.some((id) => !omittedFailureEntries.has(id))) usageTracker.clear();
		// Keep saved event IDs even before the branch view exposes their entries.
		for (const id of edits.invalidating) invalidatingBranchEntries.add(id);
		for (const id of edits.omittedFailures) omittedFailureEntries.add(id);
		const projection = projectActiveBranchIncremental(branch, projectionWatermark, {
			recoverIncomplete: restoring, interruptedEntryIds: restoredInterruptedEntryIds,
		});
		projectionWatermark = projection.watermark;
		const projected = projection.items;
		if (restoring) restoredInterruptedEntryIds = new Set(projected
			.filter((item) => item.kind === "modelTurn" && item.interruptedByRestore)
			.map((item) => item.id));
		canonicalSessionMessages = persistentSessionMessages(ctx);
		allItems = projected;
		return projected;
	};
	const visibleHistoryChanged = (items: readonly HistoryItem[]): boolean => {
		let index = 0;
		for (const item of items) {
			if (!isRecoverableHistoryItem(item)) continue;
			if (item.id !== visibleHistoryIds[index++]) return true;
		}
		return index !== visibleHistoryIds.length;
	};
	const snapshot = (ctx: ExtensionContext): HistorySnapshot => {
		const projected = refresh(ctx);
		if (visibleHistoryChanged(projected)) {
			navigator.rebuild(projected);
			visibleHistoryIds = projected.filter(isRecoverableHistoryItem).map((item) => item.id);
		}
		return { allItems, navigator };
	};
	const refreshSafely = (ctx: ExtensionContext, restoring = false) => {
		try {
			refresh(ctx, restoring);
		} catch (error) {
			usageTracker.clear();
			canonicalSessionMessages = undefined;
			ctx.ui.notify(`Context paging navigation is unavailable: ${errorMessage(error)}`, "error");
		}
	};

	pi.registerCommand("context-paging", {
		description: "Enable, disable, or rotate context paging for this session, or show status and stats",
		handler: async (args, ctx) => {
			const action = args.trim();
			if (action === "stats") {
				try {
					ctx.ui.notify(await contextPagingStats(ctx, isEnabled(), resolvedSettings.tokenBudget, latestInput), "info");
				} catch (error) {
					ctx.ui.notify(`Context paging stats are unavailable: ${errorMessage(error)}`, "warning");
				}
				return;
			}
			const rotateCommand = parseRotateCommand(action);
			if (rotateCommand.kind === "invalid") {
				ctx.ui.notify(COMMAND_USAGE, "warning");
				return;
			}
			if (rotateCommand.kind === "rotate") {
				if (!isEnabled()) {
					ctx.ui.notify("Context paging is disabled for this session.", "warning");
					return;
				}
				const { tokenBudget } = resolvedSettings;
				const requested = rotateCommand.trimToTokens ?? resolvedSettings.trimToTokens;
				// selectContext caps the target at the budget, so a target at or above it would rotate nothing.
				if (tokenBudget <= requested) {
					ctx.ui.notify(`Rotation target must be below the ${tokenBudget.toLocaleString("en-US")}-token budget.`, "warning");
					return;
				}
				let effective: number;
				try {
					// A model window below tokenBudget scales the target down, so we show the target selection will use.
					effective = contextTokenLimits({
						tokenBudget, trimToTokens: requested, modelContextWindow: ctx.model?.contextWindow,
					}).trimToTokens;
				} catch (error) {
					ctx.ui.notify(`Context paging cannot rotate: ${errorMessage(error)}`, "warning");
					return;
				}
				pendingRotation = { trimToTokens: rotateCommand.trimToTokens };
				pi.events?.emit("context-paging:changed", undefined);
				ctx.ui.notify(`Context paging will rotate to ${effective.toLocaleString("en-US")} tokens on the next request.`, "info");
				return;
			}
			if (action === "on" || action === "off") {
				const enabled = action === "on";
				// Off/on keeps the cut, as a model switch does: flipping through an unpaged model back to a paged one then
				// re-sends the prefix that model's cache still holds. A disabled session skips the context hook, so its
				// accounting is stale, and turning paging on drops a rotation queued before it.
				if (enabled !== isEnabled()) {
					resetModelAccounting();
					pendingRotation = undefined;
				}
				sessionEnabled = enabled;
				pi.events?.emit("context-paging:changed", undefined);
				publishStatus(ctx);
			} else if (action !== "" && action !== "status") {
				ctx.ui.notify(COMMAND_USAGE, "warning");
				return;
			}
			ctx.ui.notify(`Context paging is ${isEnabled() ? "enabled" : "disabled"} for this session.`, "info");
		},
	});

	registerContextPagingTools(pi, {
		snapshot,
	});

	// Dry-runs a queued rotation (or returns the in-flight paged request's estimate until its reply reports usage) so
	// pi-compact-ag's footer can show the low-trim size that will be sent after a restart or rotation countdown.
	pi.events?.on("context-paging:estimate", (event) => {
		const query = event as { ctx: ExtensionContext; tokens?: number };
		if (!isEnabled()) return;
		if (inFlightPagedTokens !== undefined) {
			query.tokens = inFlightPagedTokens;
			return;
		}
		if (!pendingRotation) return;
		try {
			const rawHistoryItems = refresh(query.ctx);
			const persistent = canonicalSessionMessages ?? persistentSessionMessages(query.ctx);
			if (persistent.length === 0) return;
			usageTracker.bindKeys(historyItemKeyResolver(rawHistoryItems));
			const charsPerToken = modelCharsPerToken(query.ctx.model);
			const systemPrompt = query.ctx.getSystemPrompt();
			const activeTools = activeResidentTools(pi);
			const residentTokens = residentTokenEstimate({ systemPrompt, activeTools, charsPerToken });
			// A 0-token trailing user prompt closes the last saved turn so selectContext can evict it as a
			// completedTurn, matching the grouping the next real prompt will see.
			const messages: AgentMessage[] = [...persistent, { role: "user", content: "", timestamp: 0 }];
			const contextTokens = usageTracker.prepare(
				messages, residentTokens, query.ctx.getContextUsage()?.tokens, messages, charsPerToken,
			);
			const selection = selectContext({
				messages,
				systemPrompt,
				activeTools,
				charsPerToken,
				modelContextWindow: query.ctx.model?.contextWindow,
				tokenBudget: resolvedSettings.tokenBudget,
				trimToTokens: pendingRotation.trimToTokens ?? resolvedSettings.trimToTokens,
				rotate: true,
				cutState: cutState.peek(rawHistoryItems),
				contextTokens,
				tokenEstimates: usageTracker.tokenEstimates,
				rawHistoryItems,
			});
			if (selection.advanced) query.tokens = Math.round(selection.estimatedTokens);
		} catch {
			// Leave query.tokens unset if history or settings cannot be selected.
		}
	});

	pi.on("session_start", async (_event, ctx) => {
		sessionEnabled = undefined;
		resetPagingState();
		invalidatingBranchEntries = new Set();
		omittedFailureEntries = new Set();
		try {
			if (!settingsSources) {
				resolvedSettings = { ...resolvedSettings, enabled: false };
				resolvedSettings = resolveContextPagingSettings(await loadSettings(ctx));
			}
		} finally {
			publishStatus(ctx);
		}
		refreshSafely(ctx, true);
	});
	pi.on("session_shutdown", (_event, ctx) => {
		if (ctx.hasUI) ctx.ui.setStatus("context-paging", undefined);
	});
	pi.on("turn_end", (event, ctx) => {
		usageTracker.recordResponse(event.message);
		if (inFlightPagedTokens !== undefined) {
			inFlightPagedTokens = undefined;
			pi.events?.emit("context-paging:changed", undefined);
		}
		latestInput = reportedInputTokens(event.message) ?? (latestInput?.estimated ? latestInput : undefined);
		refreshSafely(ctx);
	});
	pi.on("session_tree", (_event, ctx) => {
		resetPagingState();
		invalidatingBranchEntries = new Set();
		omittedFailureEntries = new Set();
		refreshSafely(ctx, true);
	});
	// A model switch invalidates tokenizer calibration, not the session's paged prefix or a pending user rotation:
	// un-cutting evicted history on model_select re-sends old context onto the new model's cold cache.
	pi.on("model_select", () => {
		resetModelAccounting();
	});
	pi.on("session_compact", (event) => {
		const id = event.compactionEntry?.id;
		if (id && invalidatingBranchEntries.has(id)) return;
		resetPagingState();
		if (id) invalidatingBranchEntries.add(id);
	});
	pi.on("context", (event, ctx) => {
		if (!isEnabled()) return;
		warnAboutTrimTarget(ctx);

		let rawHistoryItems: readonly HistoryItem[] | undefined;
		try {
			rawHistoryItems = refresh(ctx);
		} catch (error) {
			usageTracker.clear();
			canonicalSessionMessages = undefined;
			ctx.ui.notify(`Context paging history is unavailable: ${errorMessage(error)}`, "error");
		}
		usageTracker.bindKeys(rawHistoryItems ? historyItemKeyResolver(rawHistoryItems) : undefined);

		// The rotation stays queued until selection succeeds, so an aborted provider call does not lose it.
		const rotation = pendingRotation;
		try {
			const charsPerToken = modelCharsPerToken(ctx.model);
			const systemPrompt = ctx.getSystemPrompt();
			const activeTools = activeResidentTools(pi);
			const residentTokens = residentTokenEstimate({ systemPrompt, activeTools, charsPerToken });
			const outgoingOnly = canonicalSessionMessages
				? usageTracker.outgoingOnly(event.messages, canonicalSessionMessages)
				: undefined;
			const persistent = canonicalSessionMessages ?? [];
			const contextTokens = usageTracker.prepare(
				event.messages, residentTokens, ctx.getContextUsage()?.tokens, persistent, charsPerToken,
			);
			const selectionLimits = {
				modelContextWindow: ctx.model?.contextWindow,
				tokenBudget: resolvedSettings.tokenBudget,
				trimToTokens: rotation?.trimToTokens ?? resolvedSettings.trimToTokens,
			};
			const selection = selectContext({
				messages: event.messages,
				systemPrompt,
				activeTools,
				charsPerToken,
				...selectionLimits,
				rotate: rotation !== undefined,
				cutState: cutState.prepare(rawHistoryItems),
				contextTokens,
				tokenEstimates: usageTracker.tokenEstimates,
				outgoingOnly,
				rawHistoryItems,
			});
			// Unknown canonical provenance is an empty trusted subset, never the outgoing request.
			usageTracker.recordSelection(selection.messages, residentTokens, persistent, charsPerToken);
			cutState.commit(selection.cutState);
			if (rotation) {
				// Cleared alongside the commit: this handler is synchronous, so later tool calls in the turn do not rotate again.
				pendingRotation = undefined;
				const outcome = rotationOutcome(selection, contextTokenLimits(selectionLimits).trimToTokens);
				ctx.ui.notify(outcome.message, outcome.level);
			}
			inFlightPagedTokens = selection.advanced ? Math.round(selection.estimatedTokens) : undefined;
			latestInput = { tokens: selection.estimatedTokens, estimated: true };
			return { messages: selection.messages };
		} catch (error) {
			inFlightPagedTokens = undefined;
			ctx.abort();
			ctx.ui.notify(`Context paging aborted this provider call: ${errorMessage(error)}`, "error");
			return { messages: event.messages };
		}
	});
	pi.on("session_before_compact", async (event) => {
		if (!isEnabled()) return;
		if (event.reason === "threshold" || event.reason === "overflow") return { cancel: true };
		usageTracker.clear();
	});
}
