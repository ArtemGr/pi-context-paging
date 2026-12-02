import { estimateTokens } from "@earendil-works/pi-coding-agent";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { calibrateResponse, type ContextTokenEstimates, type ResponseCalibration } from "./context-calibration.ts";
import { MessageCostCache, type MessageKeyResolver } from "./context-costs.ts";
import { DEFAULT_CHARS_PER_TOKEN, scaleTokenEstimate } from "./context-policy.ts";
import { toolCallSignature } from "./selection-history.ts";

type SnapshotMessage = {
	message: AgentMessage;
	fingerprint: string;
	tokens: number;
	persistent: boolean;
};

type SelectedRequest = {
	messages: readonly SnapshotMessage[];
	residentTokens: number;
	charsPerToken: number;
};

type ResponseAnchor = SelectedRequest & {
	response: SnapshotMessage;
	calibration?: ResponseCalibration;
};

function validUsageTokens(value: unknown): value is number {
	return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function usageTokens(message: AgentMessage): number | undefined {
	if (message.role !== "assistant") return undefined;
	const assistant = message as AgentMessage & {
		stopReason?: unknown;
		usage?: Record<string, unknown>;
	};
	if (assistant.stopReason === "aborted" || assistant.stopReason === "error" || !assistant.usage) return undefined;
	// This is Pi's calculateContextTokens choice: a truthy total wins over components.
	const components = (assistant.usage.input as number)
		+ (assistant.usage.output as number)
		+ (assistant.usage.cacheRead as number)
		+ (assistant.usage.cacheWrite as number);
	const total = assistant.usage.totalTokens || components;
	return validUsageTokens(total) ? total : undefined;
}

function stableValue(value: unknown): unknown {
	if (Array.isArray(value)) return value.map(stableValue);
	if (value !== null && typeof value === "object") {
		return Object.fromEntries(Object.entries(value as Record<string, unknown>)
			.sort(([left], [right]) => left.localeCompare(right))
			.map(([key, child]) => [key, stableValue(child)]));
	}
	return value;
}

/** Position of each assistant tool-call signature that occurs once; -1 marks a repeat and always fails the order check. */
function uniqueSignaturePositions(messages: readonly AgentMessage[]): Map<string, number> {
	const positions = new Map<string, number>();
	messages.forEach((message, index) => {
		const signature = toolCallSignature(message);
		if (signature !== undefined) positions.set(signature, positions.has(signature) ? -1 : index);
	});
	return positions;
}

/** Links a successful provider response to the exact context snapshot selected for it. */
export class ContextUsageTracker {
	private pending: SelectedRequest | undefined;
	private anchor: ResponseAnchor | undefined;
	private residentOverhead: number | undefined;
	private preparedTokenEstimates: ContextTokenEstimates | undefined;
	/** Valid only for the original messages of the latest successful prepare(). */
	get tokenEstimates(): ContextTokenEstimates | undefined { return this.preparedTokenEstimates; }
	private readonly fingerprints = new WeakMap<AgentMessage, string>();
	private readonly estimates = new WeakMap<AgentMessage, number>();
	private readonly costs: MessageCostCache | undefined;
	private keyFor: MessageKeyResolver | undefined;

	constructor(costs?: MessageCostCache) {
		this.costs = costs;
	}

	/** Binds entry-derived cache keys for the current request's messages; call after refreshing raw items. */
	bindKeys(resolver: MessageKeyResolver | undefined): void {
		this.keyFor = resolver;
	}

	prepare(
		messages: readonly AgentMessage[],
		residentTokens: number,
		contextTokens: unknown,
		persistentMessages?: readonly AgentMessage[],
		charsPerToken = DEFAULT_CHARS_PER_TOKEN,
	): number | undefined {
		this.preparedTokenEstimates = undefined;
		if (!validUsageTokens(contextTokens) || !this.anchor || !Number.isFinite(residentTokens) || residentTokens < 0) return undefined;
		const persistent = persistentMessages ?? messages;
		let persistentResponseIndex = persistent.length - 1;
		while (persistentResponseIndex >= 0 && usageTokens(persistent[persistentResponseIndex]!) === undefined) {
			persistentResponseIndex--;
		}
		if (persistentResponseIndex < 0
			|| this.fingerprint(persistent[persistentResponseIndex]!) !== this.anchor.response.fingerprint) return undefined;
		// Pi status includes EVERY projected persistent message after its latest usage,
		// including system/tool updates that outgoing hooks may omit; Pi sums raw estimateTokens (chars / 4) there.
		const persistentTailTokens = persistent.slice(persistentResponseIndex + 1)
			.reduce((total, message) => total + this.rawEstimate(message), 0);
		const current = this.snapshot(messages, persistent, charsPerToken);

		for (let responseIndex = current.length - 1; responseIndex >= 0; responseIndex--) {
			if (current[responseIndex]!.fingerprint !== this.anchor.response.fingerprint) continue;
			if (!current[responseIndex]!.persistent
				|| current.slice(responseIndex + 1).some(({ message }) => usageTokens(message) !== undefined)) return undefined;
			if (!this.snapshotMatches(this.anchor.messages, current.slice(0, responseIndex))) continue;
			// Recover tracked provider usage, then apply conversational and resident deltas.
			// System metadata has zero ordinary-message weight; resident inputs cover it.
			const estimate = contextTokens - persistentTailTokens
				+ this.tokens(current)
				- this.tokens(this.anchor.messages)
				- this.anchor.response.tokens
				+ residentTokens
				- this.anchor.residentTokens;
			if (!Number.isFinite(estimate)) return undefined;
			const calibration = this.anchor.calibration;
			if (!calibration || contextTokens - persistentTailTokens !== usageTokens(this.anchor.response.message)) {
				return Math.max(0, estimate);
			}
			const messageTokens = this.calibratedMessages(current, responseIndex, calibration.messageScale);
			this.preparedTokenEstimates = { residentTokens: residentTokens + calibration.residentOverheadTokens, messageTokens };
			return Math.max(0, estimate);
		}
		return undefined;
	}

	recordSelection(
		messages: readonly AgentMessage[],
		residentTokens: number,
		persistentMessages?: readonly AgentMessage[],
		charsPerToken = DEFAULT_CHARS_PER_TOKEN,
	): void {
		if (!Number.isFinite(residentTokens) || residentTokens < 0) return;
		this.pending = {
			messages: this.snapshot(messages, persistentMessages, charsPerToken), residentTokens, charsPerToken,
		};
	}

	outgoingOnly(messages: readonly AgentMessage[], persistentMessages: readonly AgentMessage[]): boolean[] {
		const positions = this.persistentPositions(messages, persistentMessages);
		// Earlier context handlers may rewrite a saved tool call, such as display labels stripped
		// from thinking text. Marking it outgoing would leave its saved results looking orphaned in
		// the active turn. Accept the rewrite only as the one outgoing assistant with the signature of
		// one saved assistant, at a saved position between its neighbouring matches. A reused call ID
		// or a moved exchange must never become the last saved exchange in place of the newest one.
		// Results keep exact matching: a recovered result must be costed by its replacement text.
		const saved = uniqueSignaturePositions(persistentMessages);
		const outgoing = uniqueSignaturePositions(messages);
		const nextExact = new Array<number>(messages.length);
		for (let index = messages.length - 1, next = persistentMessages.length; index >= 0; index--) {
			nextExact[index] = next;
			if (positions[index]! >= 0) next = positions[index]!;
		}
		let previous = -1;
		return messages.map((message, index) => {
			if (positions[index]! >= 0) {
				previous = positions[index]!;
				return false;
			}
			const signature = toolCallSignature(message);
			const position = signature === undefined || outgoing.get(signature) !== index ? undefined : saved.get(signature);
			if (position === undefined || position <= previous || position >= nextExact[index]!) return true;
			previous = position;
			return false;
		});
	}

	recordResponse(message: AgentMessage): void {
		if (!this.pending) return;
		const reportedTokens = usageTokens(message);
		if (reportedTokens !== undefined) {
			const response = this.snapshot([message], [message], this.pending.charsPerToken)[0]!;
			const calibration = calibrateResponse(this.pending.residentTokens,
				this.tokens(this.pending.messages) + response.tokens, reportedTokens, this.residentOverhead,
				this.tokens(this.pending.messages.filter(({ persistent }) => !persistent)));
			this.residentOverhead = calibration?.residentOverheadTokens ?? 0;
			this.anchor = { ...this.pending, response, calibration };
		}
		this.pending = undefined;
	}

	clear(): void {
		this.pending = undefined;
		this.anchor = undefined;
		this.residentOverhead = undefined;
		this.preparedTokenEstimates = undefined;
	}

	private calibratedMessages(current: readonly SnapshotMessage[], responseIndex: number, scale: number) {
		const messageTokens = current.map(({ tokens }) => tokens);
		let cursor = responseIndex - 1;
		// Match backwards so restored identical prefixes keep their local cost.
		// snapshotMatches already proves that this ordered subsequence exists.
		for (let index = this.anchor!.messages.length - 1; index >= 0; index--) {
			const saved = this.anchor!.messages[index]!;
			// Transient notices and instructions keep their local cost.
			if (!saved.persistent) continue;
			while (current[cursor]!.fingerprint !== saved.fingerprint || !current[cursor]!.persistent) cursor--;
			messageTokens[cursor] = saved.tokens * scale;
			cursor--;
		}
		messageTokens[responseIndex] = this.anchor!.response.tokens * scale;
		return messageTokens;
	}

	private snapshot(
		messages: readonly AgentMessage[],
		persistentMessages = messages,
		charsPerToken = DEFAULT_CHARS_PER_TOKEN,
	): SnapshotMessage[] {
		const positions = this.persistentPositions(messages, persistentMessages);
		return messages.map((message, index) => message.role === "system"
			? { message, fingerprint: this.fingerprint(message), tokens: 0, persistent: false }
			: {
				message, fingerprint: this.fingerprint(message),
				tokens: scaleTokenEstimate(this.rawEstimate(message), charsPerToken), persistent: positions[index]! >= 0,
			});
	}

	/** Saved index of each exact in-order match, or -1 for system and outgoing-only messages. */
	private persistentPositions(messages: readonly AgentMessage[], persistentMessages: readonly AgentMessage[]): number[] {
		let persistentIndex = 0;
		return messages.map((message) => {
			if (message.role === "system") return -1;
			const fingerprint = this.fingerprint(message);
			let candidateIndex = persistentIndex;
			while (
				candidateIndex < persistentMessages.length
				&& this.fingerprint(persistentMessages[candidateIndex]!) !== fingerprint
			) candidateIndex++;
			if (candidateIndex === persistentMessages.length) return -1;
			persistentIndex = candidateIndex + 1;
			return candidateIndex;
		});
	}

	private snapshotMatches(anchor: readonly SnapshotMessage[], current: readonly SnapshotMessage[]): boolean {
		const required = anchor.filter((message) => message.persistent);
		let currentIndex = 0;
		for (const message of required) {
			while (
				currentIndex < current.length
				&& (!current[currentIndex]!.persistent || current[currentIndex]!.fingerprint !== message.fingerprint)
			) currentIndex++;
			if (currentIndex === current.length) return false;
			currentIndex++;
		}
		return true;
	}

	private fingerprint(message: AgentMessage): string {
		const key = this.keyFor?.(message);
		if (this.costs) return this.costs.fingerprint(message, key, () => JSON.stringify(stableValue(message)));
		const cached = this.fingerprints.get(message);
		if (cached !== undefined) return cached;
		const fingerprint = JSON.stringify(stableValue(message));
		this.fingerprints.set(message, fingerprint);
		return fingerprint;
	}

	private rawEstimate(message: AgentMessage): number {
		const key = this.keyFor?.(message);
		if (this.costs) return this.costs.estimate(message, key, () => estimateTokens(message));
		const cached = this.estimates.get(message);
		if (cached !== undefined) return cached;
		const estimate = estimateTokens(message);
		this.estimates.set(message, estimate);
		return estimate;
	}

	private tokens(messages: readonly SnapshotMessage[]): number {
		return messages.reduce((total, message) => total + message.tokens, 0);
	}
}
