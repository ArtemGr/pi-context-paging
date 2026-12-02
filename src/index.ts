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
import { modelKey, requestLimits, RouteReports, type RequestLimits } from "./routed-model.ts";
import { alignUsageWithRequest, measuredReply, NO_RECORDS, REQUEST_SIZE_ENTRY, RequestSizes } from "./request-usage.ts";

import {
	resolveContextPagingSettings,
	settingsForModel,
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

/** Whether pi-compact-ag's settings are present (`compaction.idleSeconds`, its key, which pi has none such of, seeded
 *  by `make pi-compact-ag`), so paging runs under pi-compact-ag: it needs the cut kept across model switches and
 *  off/on, the recovery tools while paging is off, its events, and no footer status of ours. Without them paging
 *  behaves as upstream's, so upstream's tests pass unchanged. */
function piCompactAgSettings(sources: ContextPagingSettingsSources): boolean {
	const has = (settings: unknown) =>
		(settings as { compaction?: { idleSeconds?: unknown } } | undefined)?.compaction?.idleSeconds !== undefined;
	return has(sources.globalSettings) || (sources.projectTrusted && has(sources.projectSettings));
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

function modelKeyOf(model: { provider: string; id: string } | undefined): string | undefined {
	return model ? `${model.provider}/${model.id}` : undefined;
}

/** Registers context paging lifecycle hooks and the four recovery tools. */
export default function contextPagingExtension(
	pi: ExtensionAPI,
	settingsSources?: ContextPagingSettingsSources,
): void {
	let resolvedSettings: ResolvedContextPagingSettings = settingsSources
		? resolveContextPagingSettings(settingsSources)
		: resolveContextPagingSettings({ globalSettings: { contextPaging: { enabled: false } }, projectTrusted: false });
	// Kept when settings fail to load, as resolvedSettings' other values are.
	let piCompactAg = settingsSources ? piCompactAgSettings(settingsSources) : false;
	let sessionEnabled: boolean | undefined;
	let activeModelKey: string | undefined;
	const modelSettings = () => settingsForModel(resolvedSettings, activeModelKey);
	const isEnabled = () => sessionEnabled ?? modelSettings().enabled;
	const publishStatus = (ctx: ExtensionContext) => {
		// pi-compact-ag shows paging as its overlay's `p`, so this status would be a second, stale indicator.
		if (piCompactAg) return;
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
	// Size of each request sent, keyed by the reply it produced. Saved in the session and reloaded on
	// session start and tree navigation, so a restart keeps exact sizes.
	const requestSizes = new RequestSizes();
	let pendingSentTokens: number | undefined;
	const routeReports = new RouteReports(pi);
	let limitsKey: string | undefined;
	const warnedSettingPairs = new Set<string>();
	// For pi-compact-ag's footer, its only listener; upstream's test stubs of pi.events have no emit.
	const changed = () => {
		if (piCompactAg) pi.events?.emit("context-paging:changed", undefined);
	};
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
		// Recorded sizes, and the size waiting for a streaming reply, stay: they describe what was sent,
		// whichever model is active. Pi allows a model switch while a reply streams.
	};
	const warnAboutTrimTarget = (ctx: ExtensionContext) => {
		const { tokenBudget, trimToTokens, trimToTokensExplicit } = modelSettings();
		if (!isEnabled() || !trimToTokensExplicit || trimToTokens < tokenBudget) return;
		const pair = `${tokenBudget}:${trimToTokens}`;
		if (warnedSettingPairs.has(pair)) return;
		warnedSettingPairs.add(pair);
		ctx.ui.notify(`Context paging tokenBudget=${tokenBudget}, trimToTokens=${trimToTokens} leaves no headroom. A smaller trimToTokens restores room between cuts.`, "warning");
	};
	// Pi creates a new extension instance for each session, so each session warns once.
	const warnAboutSettingProblems = (ctx: ExtensionContext) => {
		const problems = [...resolvedSettings.settingProblems];
		for (const modelKey of resolvedSettings.modelOverrides.keys()) {
			const slash = modelKey.indexOf("/");
			const known = slash > 0 && ctx.modelRegistry.find(modelKey.slice(0, slash), modelKey.slice(slash + 1)) !== undefined;
			if (!known) {
				problems.push(`contextPaging.modelOverrides[${JSON.stringify(modelKey)}] matches no model Pi knows at session start.`);
			}
		}
		const message = problems.map((problem) => `- ${problem}`).join("\n");
		if (message === "") return;
		ctx.ui.notify(`Context paging found problems in these settings:\n${message}`, "warning");
	};
	let visibleHistoryIds: string[] = [];
	let invalidatingBranchEntries = new Set<string>();
	let omittedFailureEntries = new Set<string>();
	let canonicalSessionMessages: AgentMessage[] | undefined;
	let restoredInterruptedEntryIds = new Set<string>();
	const refresh = (ctx: ExtensionContext, restoring = false, branch: readonly SessionEntry[] = ctx.sessionManager.getBranch()): HistoryItem[] => {
		if (restoring) restoredInterruptedEntryIds = new Set();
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
	const refreshSafely = (ctx: ExtensionContext, restoring = false, branch?: readonly SessionEntry[]) => {
		try {
			refresh(ctx, restoring, branch);
		} catch (error) {
			usageTracker.clear();
			canonicalSessionMessages = undefined;
			ctx.ui.notify(`Context paging navigation is unavailable: ${errorMessage(error)}`, "error");
		}
	};

	/** Reloads request sizes and history from one read of the active branch. */
	const restore = (ctx: ExtensionContext) => {
		let branch: SessionEntry[] | undefined;
		try {
			branch = ctx.sessionManager.getBranch();
			requestSizes.load(branch);
		} catch {
			// Without records, replies keep their measured usage, which is safe.
			requestSizes.load([]);
		}
		refreshSafely(ctx, true, branch);
	};

	pi.registerCommand("context-paging", {
		description: "Enable, disable, or rotate context paging for this session, or show status and stats",
		handler: async (args, ctx) => {
			const action = args.trim();
			if (action === "stats") {
				try {
					ctx.ui.notify(await contextPagingStats(ctx, isEnabled(), modelSettings().tokenBudget, latestInput), "info");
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
				const { tokenBudget, trimToTokens } = modelSettings();
				const requested = rotateCommand.trimToTokens ?? trimToTokens;
				// selectContext caps the target at the budget, so a target at or above it would rotate nothing.
				if (tokenBudget <= requested) {
					ctx.ui.notify(`Rotation target must be below the ${tokenBudget.toLocaleString("en-US")}-token budget.`, "warning");
					return;
				}
				let effective: number;
				try {
					// A model window below tokenBudget scales the target down, so we show the target selection will use.
					effective = contextTokenLimits({
						tokenBudget, trimToTokens: requested, modelContextWindow: requestLimits(ctx, undefined).contextWindow,
					}).trimToTokens;
				} catch (error) {
					ctx.ui.notify(`Context paging cannot rotate: ${errorMessage(error)}`, "warning");
					return;
				}
				pendingRotation = { trimToTokens: rotateCommand.trimToTokens };
				changed();
				ctx.ui.notify(`Context paging will rotate to ${effective.toLocaleString("en-US")} tokens on the next request.`, "info");
				return;
			}
			if (action === "on" || action === "off") {
				const enabled = action === "on";
				// Under pi-compact-ag off/on keeps the cut, as a model switch does: flipping through an unpaged model back to a
				// paged one then re-sends the prefix that model's cache still holds. A disabled session skips the context hook,
				// so its accounting is stale, and turning paging on drops a rotation queued before it.
				if (enabled !== isEnabled()) {
					if (!piCompactAg) resetPagingState();
					else {
						resetModelAccounting();
						pendingRotation = undefined;
					}
				}
				sessionEnabled = enabled;
				changed();
				publishStatus(ctx);
			} else if (action !== "" && action !== "status") {
				ctx.ui.notify(COMMAND_USAGE, "warning");
				return;
			}
			const modelOverride = sessionEnabled === undefined && modelSettings().enabledByModelOverride;
			const state = isEnabled() ? "enabled" : "disabled";
			ctx.ui.notify(
				modelOverride
					? `Context paging is ${state} for ${activeModelKey} by its model override.`
					: `Context paging is ${state} for this session.`,
				"info",
			);
		},
	});

	registerContextPagingTools(pi, {
		// pi-compact-ag keeps the recovery tools active on every model, paged or not, so they work while paging is off.
		isEnabled: () => piCompactAg || isEnabled(),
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
			const { tokenBudget, trimToTokens } = modelSettings();
			const selection = selectContext({
				messages,
				systemPrompt,
				activeTools,
				charsPerToken,
				// No route report outside a request, so a virtual model pages against its own window, as rotate shows.
				modelContextWindow: requestLimits(query.ctx, undefined).contextWindow,
				tokenBudget,
				trimToTokens: pendingRotation.trimToTokens ?? trimToTokens,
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
		routeReports.close();
		activeModelKey = modelKeyOf(ctx.model);
		resetPagingState();
		invalidatingBranchEntries = new Set();
		omittedFailureEntries = new Set();
		try {
			if (!settingsSources) {
				resolvedSettings = { ...resolvedSettings, enabled: false, modelOverrides: new Map() };
				const sources = await loadSettings(ctx);
				resolvedSettings = resolveContextPagingSettings(sources);
				piCompactAg = piCompactAgSettings(sources);
			}
		} finally {
			publishStatus(ctx);
		}
		warnAboutSettingProblems(ctx);
		restore(ctx);
	});
	pi.on("session_shutdown", (_event, ctx) => {
		routeReports.close();
		if (ctx.hasUI) ctx.ui.setStatus("context-paging", undefined);
	});
	pi.on("turn_start", (_event, ctx) => {
		routeReports.open(modelKey(ctx.model));
	});
	// A request that ends before the context hook, such as a failed route, ends here.
	pi.on("message_end", (event) => {
		if (event.message.role !== "assistant") return;
		routeReports.close();
		const tokens = pendingSentTokens;
		pendingSentTokens = undefined;
		// Record only replies whose usage Pi may read.
		if (tokens === undefined || !measuredReply(event.message)) return;
		const size = { replyTimestamp: event.message.timestamp, tokens };
		requestSizes.record(size);
		pi.appendEntry(REQUEST_SIZE_ENTRY, size);
	});
	pi.on("agent_end", () => {
		routeReports.close();
	});
	pi.on("turn_end", (event, ctx) => {
		usageTracker.recordResponse(event.message);
		if (inFlightPagedTokens !== undefined) {
			inFlightPagedTokens = undefined;
			changed();
		}
		latestInput = reportedInputTokens(event.message) ?? (latestInput?.estimated ? latestInput : undefined);
		refreshSafely(ctx);
	});
	pi.on("session_tree", (_event, ctx) => {
		routeReports.close();
		resetPagingState();
		invalidatingBranchEntries = new Set();
		omittedFailureEntries = new Set();
		restore(ctx);
	});
	// Under pi-compact-ag a model switch invalidates tokenizer calibration, not the session's paged prefix or a pending
	// user rotation: un-cutting evicted history on model_select re-sends old context onto the new model's cold cache.
	pi.on("model_select", (event, ctx) => {
		routeReports.close();
		if (!piCompactAg) resetPagingState();
		else {
			resetModelAccounting();
			// Forgotten so the next request does not take the user's switch for a route change, which resets the cut.
			limitsKey = undefined;
		}
		activeModelKey = modelKeyOf(event.model);
		publishStatus(ctx);
	});
	pi.on("session_compact", (event) => {
		const id = event.compactionEntry?.id;
		if (id && invalidatingBranchEntries.has(id)) return;
		resetPagingState();
		if (id) invalidatingBranchEntries.add(id);
	});
	pi.on("context", (event, ctx) => {
		// Take the report even when disabled, so it cannot apply to a later request.
		const routeReport = routeReports.take(modelKey(ctx.model));
		pendingSentTokens = undefined;
		if (!isEnabled()) return;
		warnAboutTrimTarget(ctx);

		let limits: RequestLimits;
		try {
			limits = requestLimits(ctx, routeReport);
		} catch (error) {
			ctx.abort();
			ctx.ui.notify(`Context paging aborted this provider call: ${errorMessage(error)}`, "error");
			return { messages: event.messages };
		}
		// A virtual model can route each request to a different model, which is a model switch.
		// The user did not switch, so a rotation they queued still applies.
		if (limitsKey !== undefined && limitsKey !== limits.key) {
			const queued = pendingRotation;
			resetPagingState();
			pendingRotation = queued;
		}
		limitsKey = limits.key;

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
			// The routed model's tokenizer, as limits.key names the model whose window applies.
			const charsPerToken = modelCharsPerToken(limits.key);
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
			const { tokenBudget, trimToTokens } = modelSettings();
			const selectionLimits = {
				modelContextWindow: limits.contextWindow,
				tokenBudget,
				trimToTokens: rotation?.trimToTokens ?? trimToTokens,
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
	// Pi caps the reply from kept assistant usage, which can still count messages that paging or an
	// earlier handler removed. This runs after every `context` handler and sees the system messages,
	// and Pi sends its output as returned, so lowering usage cannot move system messages.
	// Sizes are recorded even with paging off, so a later trim can lower usage measured meanwhile.
	pi.on("context_with_system", (event, ctx) => {
		// With paging on, the `context` handler either selected this request or aborted it.
		const enabled = isEnabled();
		try {
			const aligned = alignUsageWithRequest(event.messages, enabled ? requestSizes : NO_RECORDS);
			pendingSentTokens = aligned.sentTokens;
			return aligned.messages === event.messages ? undefined : { messages: aligned.messages };
		} catch (error) {
			// The request is still valid with measured usage; only the reply room stays as Pi sets it.
			pendingSentTokens = undefined;
			if (enabled) ctx.ui.notify(`Context paging could not adjust the reply limit: ${errorMessage(error)}`, "warning");
			return undefined;
		}
	});
	pi.on("session_before_compact", async (event) => {
		if (!isEnabled()) return;
		if (event.reason === "threshold" || event.reason === "overflow") return { cancel: true };
		usageTracker.clear();
	});
}
