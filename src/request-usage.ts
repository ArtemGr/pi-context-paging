import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import { calculateContextTokens, convertToLlm, estimateTokens, type SessionEntry } from "@earendil-works/pi-coding-agent";

type AssistantMessage = Extract<AgentMessage, { role: "assistant" }>;
type SystemMessage = Extract<AgentMessage, { role: "system" }>;

/** Session entry recording the size of the request that produced a reply. */
export const REQUEST_SIZE_ENTRY = "context-paging-request-size";
export type RequestSize = { replyTimestamp: number; tokens: number };
const MAX_REQUEST_SIZES = 256;

function isRequestSize(data: unknown): data is RequestSize {
	const value = data as Partial<RequestSize> | undefined;
	return typeof value?.replyTimestamp === "number" && Number.isFinite(value.replyTimestamp)
		&& typeof value.tokens === "number" && Number.isFinite(value.tokens) && value.tokens >= 0;
}

/**
 * Size of each request sent, keyed by the timestamp of the reply it produced. A timestamp recorded
 * twice identifies neither reply, so it has no size.
 */
export class RequestSizes {
	private readonly sizes = new Map<number, number | undefined>();

	/** Replaces the records with those saved on the active branch. */
	load(branch: readonly SessionEntry[]): void {
		this.sizes.clear();
		for (const entry of branch) {
			if (entry.type === "custom" && entry.customType === REQUEST_SIZE_ENTRY && isRequestSize(entry.data)) this.record(entry.data);
		}
	}

	record({ replyTimestamp, tokens }: RequestSize): void {
		this.sizes.set(replyTimestamp, this.sizes.has(replyTimestamp) ? undefined : tokens);
		// Only recent replies can still anchor Pi's estimate.
		if (this.sizes.size > MAX_REQUEST_SIZES) this.sizes.delete(this.sizes.keys().next().value!);
	}

	get(replyTimestamp: number): number | undefined {
		return this.sizes.get(replyTimestamp);
	}
}

export type AlignedRequest = {
	messages: AgentMessage[];
	/** Tokens of the whole request, to record against the reply it produces. */
	sentTokens: number;
};

/** A request with no records: every reply keeps its measured usage. */
export const NO_RECORDS: Pick<RequestSizes, "get"> = { get: () => undefined };

/**
 * Tokens a non-system message adds to the provider request. Content a provider may leave out counts
 * as none, so removing it never earns the reply more room:
 * - messages Pi does not send, such as `!!` output;
 * - error and aborted replies, which every Pi provider drops before sending;
 * - images, which Pi's `images.blockImages` setting can replace after this runs;
 * - thinking, which many providers leave out of earlier turns.
 * When a provider does send such content, the reply cap only stays smaller than it could be.
 */
function providerCost(message: AgentMessage): number {
	if (message.role === "assistant" && (message.stopReason === "error" || message.stopReason === "aborted")) return 0;
	// Pi's extension loader exposes no provider-side estimator. For converted messages,
	// estimateTokens counts what Pi's reply cap counts.
	return convertToLlm([message]).reduce((total, provider) => {
		const sent = (provider.role === "user" || provider.role === "toolResult") && Array.isArray(provider.content)
			? { ...provider, content: provider.content.filter((block) => block.type !== "image") }
			: provider.role === "assistant"
				? { ...provider, content: provider.content.filter((block) => block.type !== "thinking") }
				: provider;
		return total + estimateTokens(sent);
	}, 0);
}

/**
 * Tokens of the system part, counted once in the merged form Pi builds with `getCurrentSystemMessage`.
 * Most providers always send that form, and Pi switches to it once a `context` handler changes the
 * request. Counting it the same way on both sides keeps a layout change from looking like removed
 * history: text a later system message replaced, or tools it removed, are not counted.
 */
function systemCost(systems: readonly SystemMessage[]): number {
	const head = getCurrentSystemMessage(systems);
	return head ? estimateTokens(head) : 0;
}

/** A finished reply whose usage Pi may read. */
export function measuredReply(message: AgentMessage): AssistantMessage | undefined {
	if (message.role !== "assistant" || message.stopReason === "aborted" || message.stopReason === "error") return undefined;
	return message.usage && calculateContextTokens(message.usage) > 0 ? message : undefined;
}

function replyTimestampCounts(messages: readonly AgentMessage[]): Map<number, number> {
	const counts = new Map<number, number>();
	for (const message of messages) {
		if (message.role === "assistant") counts.set(message.timestamp, (counts.get(message.timestamp) ?? 0) + 1);
	}
	return counts;
}

/**
 * Pi sizes the reply from the usage on one kept assistant reply plus estimates of the messages after
 * it. That usage was measured on the request that produced the reply. When paging or an earlier
 * handler has since removed or shortened messages before the reply, the usage still counts them, and
 * Pi can leave almost no room for the reply.
 *
 * Takes the full request, system messages included, as a `context_with_system` handler sees it. In
 * this copy only, each reply's usage is lowered by how much the messages before it have shrunk since
 * it was measured. Every reply gets its own value and none is raised, so whichever reply Pi reads, its
 * estimate can only fall. Messages after a reply do not change its value. A reply whose timestamp is
 * not unique keeps its measured usage, because it cannot be matched to its measurement.
 *
 * A reply without a recorded size, for example from a session saved before paging recorded sizes,
 * also keeps its measured usage. That can leave Pi's cap too small, but never too large.
 */
export function alignUsageWithRequest(messages: AgentMessage[], sizes: Pick<RequestSizes, "get">): AlignedRequest {
	let counts: Map<number, number> | undefined;
	let aligned: AgentMessage[] | undefined;
	const systems: SystemMessage[] = [];
	// Costed when a system message arrives, not for every reply.
	let systemTokens = 0;
	let messageTokens = 0;
	for (let index = 0; index < messages.length; index++) {
		const message = messages[index]!;
		const reply = measuredReply(message);
		if (reply) {
			counts ??= replyTimestampCounts(messages);
			const sent = counts.get(reply.timestamp) === 1 ? sizes.get(reply.timestamp) : undefined;
			const measured = calculateContextTokens(reply.usage);
			const tokens = sent === undefined ? measured : Math.max(1, Math.round(measured - (sent - messageTokens - systemTokens)));
			if (tokens < measured) {
				aligned ??= [...messages];
				aligned[index] = { ...reply, usage: { ...reply.usage, input: tokens, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: tokens } };
			}
		}
		if (message.role === "system") {
			systems.push(message);
			systemTokens = systemCost(systems);
		} else messageTokens += providerCost(message);
	}
	return { messages: aligned ?? messages, sentTokens: messageTokens + systemTokens };
}
