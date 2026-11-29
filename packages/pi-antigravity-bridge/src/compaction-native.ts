// Project persisted `agy-native-event` custom entries into Pi's compaction
// preparation so compaction summaries and `<read-files>` / `<modified-files>`
// retain native Antigravity tool work before `rotateSessionOnCompaction()`
// destroys the live agy conversation.
//
// Why ALL native events since the last compaction (including those after
// `firstKeptEntryId`): Pi's session projection ignores `type: "custom"`
// entries, so native tool events never survive in the kept tail sent to a
// rotated agy conversation. Without projecting them here, a mid-turn
// compaction after a large native read batch loses every file read and causes
// the fresh conversation to re-read the exact same files in a loop.

import type { AssistantMessage, JsonObject, ToolResultMessage, Usage } from "@earendil-works/pi-ai";
import {
	buildSessionProjection,
	convertToLlm,
	serializeConversation,
	type SessionEntry,
} from "@earendil-works/pi-coding-agent";
import {
	STREAM_JSON_PROMPT_CAP,
	STREAM_JSON_PROMPT_MARGIN,
	type NativeDisplayEvent,
} from "./provider.js";

export const AGY_NATIVE_EVENT_TYPE = "agy-native-event";

/** EventBus channel emitted by earlier-precedence `session_before_compact`
 *  extensions after they build their working copy of `preparation` (including
 *  any span-local `fileOps` rebuild) and final `customInstructions`, and
 *  before calling `compact()`. Callers must consume the enriched
 *  `preparation.fileOps` directly afterward rather than rebuilding `fileOps`
 *  from messages post-event, which would drop the paths of successful native
 *  edits/writes omitted from the projection by budget. Leaves
 *  `event.preparation` untouched for Pi's default fallback. */
export const COMPACTION_PREPARE_EVENT = "compaction:prepare";

/** Total serialized character cap across all projected native tool calls,
 *  arguments, results, and framing notes per ACP compaction (~20k tokens). */
export const MAX_NATIVE_COMPACTION_CHARS = 80_000;

/** Per-event result body cap (below Pi's 2,000-char serializeConversation cap). */
export const MAX_NATIVE_EVENT_OUTPUT_CHARS = 1_500;

const NATIVE_READ_TOOLS = new Set(["read_file", "view_file"]);
const NATIVE_EDIT_TOOLS = new Set([
	"edit_file",
	"replace_file",
	"replace_file_content",
	"multi_replace_file_content",
]);
const NATIVE_WRITE_TOOLS = new Set(["write_file", "write_to_file", "create_file"]);

// Exact character/byte costs matching Pi's `serializeConversation()` (all ASCII framing):
//   Note:       `[Assistant]: ${text}` + `\n\n` separator
//   Tool pair:  `[Assistant tool calls]: ${name}(${argsStr})\n\n[Tool result]: ${body}` + `\n\n`
const NOTE_PREFIX_CHARS = "[Assistant]: ".length;
const PART_SEP_CHARS = 2; // "\n\n"
const TOOL_CALL_FIXED_CHARS =
	"[Assistant tool calls]: ".length + "()".length + PART_SEP_CHARS + "[Tool result]: ".length + PART_SEP_CHARS;
const PI_SERIALIZE_RESULT_CAP = 2_000;
const MAX_OVERFLOW_TOOL_NAME_CHARS = 48;
const TRUNC_SUFFIX = "\n[... truncated for compaction]";

// Pi's stream-json compaction prompt framing (tags + SUMMARIZATION_PROMPT /
// UPDATE_SUMMARIZATION_PROMPT / TURN_PREFIX_SUMMARIZATION_PROMPT) plus ~50B
// margin; companion extensions pass their final `customInstructions` on
// `compaction:prepare`, which `streamJsonNativeBudgets()` measures directly.
const STREAM_JSON_INIT_OVERHEAD_BYTES = 960;
const STREAM_JSON_UPDATE_OVERHEAD_BYTES = 1_420;
const STREAM_JSON_TURN_PREFIX_OVERHEAD_BYTES = 750;

const POST_CUT_SAME_HEADER =
	"[Antigravity native tool activity later in this split turn, recorded here because native events are lost on conversation rotation]:";
const POST_CUT_OTHER_HEADER =
	"[Antigravity native tool activity during the retained recent turn(s), recorded here because native events are lost on conversation rotation]:";

export interface CompactionFileOpsLike {
	read: Set<string>;
	written: Set<string>;
	edited: Set<string>;
}

export interface CompactionPreparationLike {
	firstKeptEntryId: string;
	messagesToSummarize: unknown[];
	turnPrefixMessages: unknown[];
	isSplitTurn: boolean;
	previousSummary?: string;
	fileOps: CompactionFileOpsLike;
}

export interface StreamJsonRequestBudgets {
	historyBytes: number;
	turnPrefixBytes: number;
}

export interface BranchEntryLike {
	type?: string;
	id?: string;
	parentId?: string | null;
	customType?: string;
	timestamp?: string;
	firstKeptEntryId?: string;
	summary?: string;
	targetId?: string;
	replacement?: unknown;
	data?: unknown;
	message?: { role?: string };
}

interface ActiveEntry {
	rawIndex: number;
	activeIndex: number;
	entry: BranchEntryLike;
	/** Model-visible messages Pi's `buildSessionProjection()` produced for this
	 *  entry (after `context_edit` replacement/omission). */
	projectedMessages: readonly unknown[];
}

interface CollectedNativeEvent {
	activeIndex: number;
	rawIndex: number;
	timestamp: number;
	event: NativeDisplayEvent;
	zone: "history" | "turnPrefix" | "postCutSameTurn" | "postCutOtherTurns";
	toolName: string;
	fileOp?: "read" | "edited" | "written";
	args: JsonObject;
	argsStrSize: number;
	callOverhead: number;
	rawBody: string;
}

interface BucketSelection {
	kept: CollectedNativeEvent[];
	omitted: CollectedNativeEvent[];
	budget: number;
}

/** Deterministic model / toolCallId prefixes attached to synthetic messages
 *  produced by `injectNativeEventsForCompaction`. Using plain strings on
 *  standard SDK fields ensures synthetic messages remain identifiable across
 *  both shallow copies (`{ ...preparation }`) and `structuredClone(preparation)`
 *  while conforming to Pi's `AssistantMessage` / `ToolResultMessage` types. */
const AGY_NATIVE_MODEL_PREFIX = "agy-native-compaction:";
const AGY_NATIVE_TOOL_CALL_PREFIX = "agy_native_compact_";

/** Plain-string provenance key stamped onto `workFileOps` whenever a projection
 *  records a `FileOpsDelta` (including zero-budget passes that only add omitted
 *  edits). Survives shallow spread and `structuredClone`, stays absent on
 *  sibling-rebuilt `fileOps` objects, and lets `projectionDeltas` store only
 *  path strings (no object references to messages or preparations). */
const AGY_FILE_OPS_PROVENANCE_KEY = "__agyNativeFileOpsId" as const;

type TaggedFileOps = CompactionFileOpsLike & {
	[AGY_FILE_OPS_PROVENANCE_KEY]?: string;
};

function extractFileOpsProjectionId(fileOps: CompactionFileOpsLike | undefined): string | null {
	if (!fileOps || typeof fileOps !== "object") return null;
	const id = (fileOps as TaggedFileOps)[AGY_FILE_OPS_PROVENANCE_KEY];
	return typeof id === "string" && id.length > 0 ? id : null;
}

/** What a projection contributed to `fileOps`: `added` holds paths absent
 *  from its input `fileOps` (undone when a later pass sees that same, tagged
 *  `fileOps`); `emitted` holds paths of its synthetic Pi tool calls (undone
 *  when a sibling rebuilt `fileOps` from messages that included them). */
interface FileOpsDelta {
	added: CompactionFileOpsLike;
	emitted: CompactionFileOpsLike;
}

const FILE_OP_KINDS = ["read", "written", "edited"] as const;

const MAX_PROJECTION_DELTAS = 512;
let nextProjectionSeq = 0;
const projectionDeltas = new Map<string, FileOpsDelta>();

function allocateProjectionId(): string {
	return `p${++nextProjectionSeq}`;
}

function emptyFileOps(): CompactionFileOpsLike {
	return { read: new Set(), written: new Set(), edited: new Set() };
}

function rememberProjectionDelta(projId: string, delta: FileOpsDelta): boolean {
	const isEmpty = (ops: CompactionFileOpsLike): boolean =>
		ops.read.size === 0 && ops.written.size === 0 && ops.edited.size === 0;
	if (isEmpty(delta.added) && isEmpty(delta.emitted)) return false;
	if (projectionDeltas.size >= MAX_PROJECTION_DELTAS) {
		const oldest = projectionDeltas.keys().next().value;
		if (oldest !== undefined) projectionDeltas.delete(oldest);
	}
	projectionDeltas.set(projId, delta);
	return true;
}

function zeroUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function extractInjectedProjectionId(m: unknown): string | null {
	if (!m || typeof m !== "object") return null;
	const rec = m as { role?: unknown; model?: unknown; toolCallId?: unknown };
	if (rec.role === "assistant" && typeof rec.model === "string" && rec.model.startsWith(AGY_NATIVE_MODEL_PREFIX)) {
		const id = rec.model.slice(AGY_NATIVE_MODEL_PREFIX.length);
		return id.length > 0 ? id : null;
	}
	if (
		rec.role === "toolResult" &&
		typeof rec.toolCallId === "string" &&
		rec.toolCallId.startsWith(AGY_NATIVE_TOOL_CALL_PREFIX)
	) {
		const rest = rec.toolCallId.slice(AGY_NATIVE_TOOL_CALL_PREFIX.length);
		const sep = rest.indexOf("_");
		return sep > 0 ? rest.slice(0, sep) : null;
	}
	return null;
}

function isInjectedNativeMessage(m: unknown): boolean {
	return extractInjectedProjectionId(m) !== null;
}

function collectMessageFileOps(messages: readonly unknown[]): CompactionFileOpsLike {
	const ops = emptyFileOps();
	const record = (name: unknown, args: unknown): void => {
		const p = args && typeof args === "object" && "path" in args ? (args as { path?: unknown }).path : undefined;
		if (typeof p !== "string" || !p) return;
		if (name === "read") ops.read.add(p);
		else if (name === "write") ops.written.add(p);
		else if (name === "edit") ops.edited.add(p);
	};
	for (const msg of messages) {
		if (!msg || typeof msg !== "object") continue;
		const rec = msg as {
			role?: string;
			content?: unknown;
			nestedCalls?: { calls?: Array<{ name?: unknown; arguments?: unknown }> };
		};
		if (rec.role === "toolResult") {
			for (const call of rec.nestedCalls?.calls ?? []) record(call.name, call.arguments);
		} else if (rec.role === "assistant" && Array.isArray(rec.content)) {
			for (const block of rec.content) {
				if (block && typeof block === "object" && (block as { type?: string }).type === "toolCall") {
					const tc = block as { name?: unknown; arguments?: unknown };
					record(tc.name, tc.arguments);
				}
			}
		}
	}
	return ops;
}

/** Return fresh message arrays and fileOps sets with any prior synthetic native
 *  messages removed, undoing only the paths those prior projections
 *  contributed (preserving inherited paths and paths of remaining genuine tool
 *  calls, and never mutating the caller's input arrays/sets, so shallow
 *  `{ ...preparation }` and `structuredClone` copies both leave Pi's fallback
 *  intact). */
function cloneAndStripInjectedNative(preparation: CompactionPreparationLike): {
	messages: unknown[];
	turnPrefix: unknown[];
	fileOps: CompactionFileOpsLike;
} {
	const projIds = new Set<string>();
	const filterCopy = (list: readonly unknown[]): unknown[] =>
		list.filter((m) => {
			const projId = extractInjectedProjectionId(m);
			if (projId === null) return true;
			projIds.add(projId);
			return false;
		});
	const messages = filterCopy(preparation.messagesToSummarize);
	const turnPrefix = filterCopy(preparation.turnPrefixMessages);
	const fileOps: CompactionFileOpsLike = {
		read: new Set(preparation.fileOps.read),
		written: new Set(preparation.fileOps.written),
		edited: new Set(preparation.fileOps.edited),
	};
	const fileOpsProjId = extractFileOpsProjectionId(preparation.fileOps);
	if (fileOpsProjId !== null) projIds.add(fileOpsProjId);

	if (projIds.size > 0) {
		const remaining = collectMessageFileOps([...messages, ...turnPrefix]);
		for (const projId of projIds) {
			const delta = projectionDeltas.get(projId);
			if (!delta) continue;
			// Same (or copied) output `fileOps`: undo exactly what was added.
			// Otherwise a sibling rebuilt `fileOps` from messages: undo what the
			// stripped synthetic calls contributed.
			const undo = projId === fileOpsProjId ? delta.added : delta.emitted;
			for (const kind of FILE_OP_KINDS) {
				for (const p of undo[kind]) {
					if (!remaining[kind].has(p)) fileOps[kind].delete(p);
				}
			}
		}
	}

	return { messages, turnPrefix, fileOps };
}

function measureText(text: string, useBytes: boolean): number {
	return useBytes ? Buffer.byteLength(text, "utf8") : text.length;
}

function sliceToBudget(raw: string, maxUnits: number, useBytes: boolean): string {
	if (maxUnits <= 0) return "";
	if (!useBytes) return raw.length <= maxUnits ? raw : raw.slice(0, maxUnits);
	if (Buffer.byteLength(raw, "utf8") <= maxUnits) return raw;
	// Walk Unicode code points so we never split a surrogate pair or UTF-8 sequence.
	let used = 0;
	let end = 0;
	for (const ch of raw) {
		const bytes = Buffer.byteLength(ch, "utf8");
		if (used + bytes > maxUnits) break;
		used += bytes;
		end += ch.length;
	}
	return raw.slice(0, end);
}

/** Compute independent remaining UTF-8 byte rooms for Pi's history summary
 *  request and split-turn prefix summary request when running on the
 *  `stream-json` engine so each single-message request stays within
 *  `STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN` (preserving newest
 *  native events and Pi's summarization + custom focus instructions). */
export function streamJsonNativeBudgets(
	preparation: CompactionPreparationLike,
	customInstructions?: string,
	promptBudgetBytes: number = STREAM_JSON_PROMPT_CAP - STREAM_JSON_PROMPT_MARGIN,
): StreamJsonRequestBudgets {
	const unmarkedHist = preparation.messagesToSummarize.filter((m) => !isInjectedNativeMessage(m));
	const existingHist = Buffer.byteLength(
		serializeConversation(convertToLlm(unmarkedHist as never[])),
		"utf8",
	);
	const prevSummaryBytes = preparation.previousSummary ? Buffer.byteLength(preparation.previousSummary, "utf8") : 0;
	const customInstrBytes = customInstructions ? Buffer.byteLength(customInstructions, "utf8") + 24 : 0;
	const histFixed = preparation.previousSummary
		? STREAM_JSON_UPDATE_OVERHEAD_BYTES + prevSummaryBytes
		: STREAM_JSON_INIT_OVERHEAD_BYTES;
	const historyBytes = Math.max(0, promptBudgetBytes - existingHist - histFixed - customInstrBytes);

	const unmarkedPrefix = preparation.turnPrefixMessages.filter((m) => !isInjectedNativeMessage(m));
	const existingPrefix =
		preparation.isSplitTurn && unmarkedPrefix.length > 0
			? Buffer.byteLength(serializeConversation(convertToLlm(unmarkedPrefix as never[])), "utf8")
			: 0;
	const turnPrefixBytes = Math.max(
		0,
		promptBudgetBytes - existingPrefix - STREAM_JSON_TURN_PREFIX_OVERHEAD_BYTES - customInstrBytes,
	);
	return { historyBytes, turnPrefixBytes };
}

function isNativeDisplayEvent(value: unknown): value is NativeDisplayEvent {
	if (!value || typeof value !== "object") return false;
	const rec = value as Record<string, unknown>;
	return typeof rec.name === "string" && rec.name.length > 0 && rec.status !== "started";
}

function parseTimestamp(iso: string | undefined): number {
	if (!iso) return 0;
	const ms = Date.parse(iso);
	return Number.isFinite(ms) ? ms : 0;
}

function statusTag(event: NativeDisplayEvent): string {
	return event.status === "failed" ? "(failed)" : "(completed)";
}

function rawEventBody(event: NativeDisplayEvent): string {
	if (event.diff && event.status !== "failed") return event.diff;
	if (event.output) return event.output;
	return "";
}

function mapToolForCompaction(event: NativeDisplayEvent): {
	toolName: string;
	fileOp?: "read" | "edited" | "written";
} {
	if (event.mcpServer) {
		const qualified = `${event.mcpServer}:${event.name}`;
		return { toolName: qualified };
	}
	// Only successful local native file operations populate Pi's fileOps / read|edit|write.
	// Failed calls preserve their attempted args under the raw tool name without claiming success.
	if (event.status !== "failed" && event.path) {
		if (NATIVE_READ_TOOLS.has(event.name)) return { toolName: "read", fileOp: "read" };
		if (NATIVE_EDIT_TOOLS.has(event.name)) return { toolName: "edit", fileOp: "edited" };
		if (NATIVE_WRITE_TOOLS.has(event.name)) return { toolName: "write", fileOp: "written" };
	}
	return { toolName: event.name };
}

function buildToolArgs(event: NativeDisplayEvent): JsonObject {
	const args: JsonObject = {};
	if (event.path) args.path = event.path;
	if (typeof event.startLine === "number" && Number.isInteger(event.startLine) && event.startLine > 0) {
		args.startLine = event.startLine;
	}
	if (typeof event.endLine === "number" && Number.isInteger(event.endLine) && event.endLine > 0) {
		args.endLine = event.endLine;
	}
	if (event.command) args.command = event.command;
	if (event.cwd) args.cwd = event.cwd;
	if (event.query) args.query = event.query;
	return args;
}

function serializedArgsSize(args: Record<string, unknown>, useBytes: boolean): number {
	const entries = Object.entries(args);
	if (entries.length === 0) return 0;
	let size = (entries.length - 1) * 2; // ", "
	for (const [k, v] of entries) {
		size += measureText(`${k}=${JSON.stringify(v)}`, useBytes);
	}
	return size;
}

function callOverheadFromSizes(toolNameSize: number, argsStrSize: number): number {
	return TOOL_CALL_FIXED_CHARS + toolNameSize + argsStrSize;
}

function noteSerializedSize(text: string, useBytes: boolean): number {
	return NOTE_PREFIX_CHARS + measureText(text, useBytes) + PART_SEP_CHARS;
}

/** Mirrors Pi's `buildContextEntries()` + `buildSessionProjection()` so cut
 *  boundaries, `context_edit` latest-edit visibility, and active entry order
 *  match `prepareCompaction()`. */
function buildActiveEntries(branchEntries: readonly BranchEntryLike[]): {
	activeEntries: ActiveEntry[];
	lastCompactionIdx: number;
	omittedIds: Set<string>;
} {
	let lastCompactionIdx = -1;
	for (let i = branchEntries.length - 1; i >= 0; i--) {
		if (branchEntries[i]?.type === "compaction") {
			lastCompactionIdx = i;
			break;
		}
	}

	const projectedByRaw = projectMessagesByRawIndex(branchEntries);
	const activeEntries: ActiveEntry[] = [];
	const push = (rawIndex: number): void => {
		activeEntries.push({
			rawIndex,
			activeIndex: activeEntries.length,
			entry: branchEntries[rawIndex]!,
			projectedMessages: projectedByRaw.get(rawIndex) ?? [],
		});
	};

	if (lastCompactionIdx === -1) {
		for (let i = 0; i < branchEntries.length; i++) push(i);
	} else {
		push(lastCompactionIdx);
		const prevKeptId = branchEntries[lastCompactionIdx]?.firstKeptEntryId;
		if (prevKeptId) {
			const prevKeptIdx = branchEntries.findIndex((e) => e?.id === prevKeptId);
			if (prevKeptIdx >= 0 && prevKeptIdx < lastCompactionIdx) {
				for (let i = prevKeptIdx; i < lastCompactionIdx; i++) push(i);
			}
		}
		for (let i = lastCompactionIdx + 1; i < branchEntries.length; i++) push(i);
	}

	// Pi applies only the latest `context_edit` per targetId: a later replacement
	// restores an entry previously removed by a null edit.
	const latestEdits = new Map<string, BranchEntryLike>();
	for (const { entry } of activeEntries) {
		if (entry.type === "context_edit" && typeof entry.targetId === "string") {
			latestEdits.set(entry.targetId, entry);
		}
	}
	const omittedIds = new Set<string>();
	for (const [targetId, edit] of latestEdits) {
		if (edit.replacement === null) omittedIds.add(targetId);
	}

	return { activeEntries, lastCompactionIdx, omittedIds };
}

/** Run Pi's exported `buildSessionProjection()` over the branch and return
 *  each raw entry's model-visible messages (with `context_edit` replacements
 *  keeping the original role and timestamp). Branch entries are re-linked as a
 *  single path so minimal or id-less inputs project identically. */
function projectMessagesByRawIndex(branchEntries: readonly BranchEntryLike[]): Map<number, readonly unknown[]> {
	const out = new Map<number, readonly unknown[]>();
	if (branchEntries.length === 0) return out;
	const rawIndexByCopy = new Map<object, number>();
	const usedIds = new Set<string>();
	const linked: BranchEntryLike[] = [];
	let prevId: string | null = null;
	for (let i = 0; i < branchEntries.length; i++) {
		const e = branchEntries[i] ?? {};
		const id = typeof e.id === "string" && e.id && !usedIds.has(e.id) ? e.id : `__agy_entry_${i}`;
		usedIds.add(id);
		const copy: BranchEntryLike =
			e.type === "message" && (!e.message || typeof e.message !== "object")
				? { ...e, id, parentId: prevId, type: "custom" }
				: { ...e, id, parentId: prevId };
		rawIndexByCopy.set(copy, i);
		linked.push(copy);
		prevId = id;
	}
	let projection: ReturnType<typeof buildSessionProjection>;
	try {
		projection = buildSessionProjection(linked as unknown as SessionEntry[], prevId);
	} catch {
		return out;
	}
	for (const pe of projection.entries) {
		const raw = rawIndexByCopy.get(pe.sourceEntry as object);
		if (raw === undefined) continue;
		out.set(
			raw,
			pe.messages.filter((m) => (m as { role?: unknown }).role !== "system"),
		);
	}
	return out;
}

function messageRoleTsKey(msg: unknown, fallbackTs: number): string | null {
	if (!msg || typeof msg !== "object") return null;
	const rec = msg as { role?: unknown; timestamp?: unknown };
	if (typeof rec.role !== "string") return null;
	const ts = typeof rec.timestamp === "number" && rec.timestamp > 0 ? rec.timestamp : fallbackTs;
	return ts > 0 ? `${rec.role}\0${ts}` : null;
}

/** First element of ascending `list` that is `>= min`, or -1. */
function firstAtOrAbove(list: readonly number[], min: number): number {
	let lo = 0;
	let hi = list.length;
	while (lo < hi) {
		const mid = (lo + hi) >>> 1;
		if (list[mid]! < min) lo = mid + 1;
		else hi = mid;
	}
	return lo < list.length ? list[lo]! : -1;
}

/** Anchor each surviving message in `target` to its originating projected entry
 *  in `activeEntries[zoneStart..zoneEnd)` so pruning earlier messages never
 *  shifts later messages ahead of earlier native tool events. Matches are
 *  monotonic and indexed: exact reference first, then `(role, timestamp)`,
 *  tie-broken by serialized content only within colliding buckets. Falls back
 *  to 1-to-1 positional mapping only when nothing matches and counts agree. */
function anchorMessagesToProjectedEntries(
	activeEntries: readonly ActiveEntry[],
	zoneStart: number,
	zoneEnd: number,
	target: readonly unknown[],
): { byZoneIndex: Map<number, unknown[]>; trailing: unknown[] } {
	const slotZone: number[] = [];
	const slotMsg: unknown[] = [];
	const byRef = new Map<unknown, number[]>();
	const byKey = new Map<string, number[]>();
	for (let i = zoneStart; i < zoneEnd; i++) {
		const active = activeEntries[i]!;
		const entryTs = parseTimestamp(active.entry.timestamp);
		for (const msg of active.projectedMessages) {
			const slot = slotZone.length;
			slotZone.push(i);
			slotMsg.push(msg);
			const refs = byRef.get(msg);
			if (refs) refs.push(slot);
			else byRef.set(msg, [slot]);
			const key = messageRoleTsKey(msg, entryTs);
			if (key !== null) {
				const list = byKey.get(key);
				if (list) list.push(slot);
				else byKey.set(key, [slot]);
			}
		}
	}

	const byZoneIndex = new Map<number, unknown[]>();
	const trailing: unknown[] = [];
	if (target.length === 0) return { byZoneIndex, trailing };

	const serializeOne = (m: unknown): string =>
		serializeConversation(convertToLlm([m] as Parameters<typeof convertToLlm>[0]));
	const contentByKey = new Map<string, Map<string, number[]>>();
	const contentIndex = (key: string, bucket: readonly number[]): Map<string, number[]> => {
		let idx = contentByKey.get(key);
		if (!idx) {
			idx = new Map();
			for (const slot of bucket) {
				const text = serializeOne(slotMsg[slot]);
				const list = idx.get(text);
				if (list) list.push(slot);
				else idx.set(text, [slot]);
			}
			contentByKey.set(key, idx);
		}
		return idx;
	};

	const matchedZone: Array<number | undefined> = new Array(target.length).fill(undefined);
	let nextSlot = 0;
	let matchedCount = 0;
	for (let k = 0; k < target.length; k++) {
		const msg = target[k];
		const refs = byRef.get(msg);
		let slot = refs ? firstAtOrAbove(refs, nextSlot) : -1;
		if (slot < 0) {
			const key = messageRoleTsKey(msg, 0);
			const bucket = key !== null ? byKey.get(key) : undefined;
			if (key !== null && bucket) {
				if (bucket.length > 1) {
					const same = contentIndex(key, bucket).get(serializeOne(msg));
					if (same) slot = firstAtOrAbove(same, nextSlot);
				}
				if (slot < 0) slot = firstAtOrAbove(bucket, nextSlot);
			}
		}
		if (slot >= 0) {
			matchedZone[k] = slotZone[slot]!;
			nextSlot = slot + 1;
			matchedCount += 1;
		}
	}

	if (matchedCount === 0 && slotZone.length === target.length) {
		for (let k = 0; k < target.length; k++) {
			const zi = slotZone[k]!;
			const bucket = byZoneIndex.get(zi);
			if (bucket) bucket.push(target[k]!);
			else byZoneIndex.set(zi, [target[k]!]);
		}
		return { byZoneIndex, trailing };
	}

	// Place each matched message at its anchored projected entry; attach any
	// unmatched message just before the next matched anchor (or trailing if none).
	let pendingUnmatched: unknown[] = [];
	for (let k = 0; k < target.length; k++) {
		const pos = matchedZone[k];
		if (pos === undefined) {
			pendingUnmatched.push(target[k]!);
			continue;
		}
		const bucket = byZoneIndex.get(pos) ?? [];
		if (pendingUnmatched.length > 0) {
			bucket.push(...pendingUnmatched);
			pendingUnmatched = [];
		}
		bucket.push(target[k]!);
		byZoneIndex.set(pos, bucket);
	}
	if (pendingUnmatched.length > 0) trailing.push(...pendingUnmatched);
	return { byZoneIndex, trailing };
}

const TURN_START_MESSAGE_ROLES = new Set([
	"user",
	"bashExecution",
	"custom",
	"branchSummary",
	"compactionSummary",
]);

/** Matches Pi's `isProjectedTurnStart()` (`user`, `bashExecution`, `custom`,
 *  `branchSummary`, `compactionSummary`, plus `custom_message` and non-empty
 *  `branch_summary` entries). */
function isTurnStartActiveEntry(entry: BranchEntryLike, omittedIds: ReadonlySet<string>): boolean {
	if (entry.type === "compaction") return false;
	if (entry.id && omittedIds.has(entry.id)) return false;
	if (entry.type === "custom_message") return true;
	if (entry.type === "branch_summary") return Boolean(entry.summary);
	if (entry.type === "message") {
		return typeof entry.message?.role === "string" && TURN_START_MESSAGE_ROLES.has(entry.message.role);
	}
	return false;
}

function shortToolLabel(name: string): string {
	return name.length > MAX_OVERFLOW_TOOL_NAME_CHARS
		? `${name.slice(0, MAX_OVERFLOW_TOOL_NAME_CHARS - 3)}...`
		: name;
}

function formatOverflowNoteFromCounts(
	omittedCount: number,
	byTool: ReadonlyMap<string, number>,
	failed: number,
	shownCount: number,
): string {
	const nonzero = [...byTool.entries()].filter(([, count]) => count > 0);
	const breakdown = nonzero
		.sort((a, b) => b[1] - a[1])
		.slice(0, 6)
		.map(([name, count]) => `${count} ${shortToolLabel(name)}`)
		.join(", ");
	const tail = nonzero.length > 6 ? `, +${nonzero.length - 6} other tools` : "";
	if (shownCount === 0) {
		return `[Antigravity native activity truncated: ${omittedCount} native ${omittedCount === 1 ? "call" : "calls"} omitted (${breakdown}${tail}; ${failed} failed) due to compaction budget]`;
	}
	return `[Antigravity native activity truncated: ${omittedCount} earlier native ${omittedCount === 1 ? "call" : "calls"} omitted (${breakdown}${tail}; ${failed} failed); showing the ${shownCount} most recent ${shownCount === 1 ? "call" : "calls"} below]`;
}

function noteMessage(text: string, timestamp: number, projId: string): AssistantMessage {
	return {
		role: "assistant",
		content: [{ type: "text", text }],
		api: "agy-bridge",
		provider: "antigravity",
		model: `${AGY_NATIVE_MODEL_PREFIX}${projId}`,
		usage: zeroUsage(),
		stopReason: "stop",
		timestamp,
	};
}

function clampBody(raw: string, maxUnits: number, useBytes: boolean): string {
	if (measureText(raw, useBytes) <= maxUnits) return raw;
	const suffixSize = measureText(TRUNC_SUFFIX, useBytes);
	if (maxUnits <= suffixSize) return sliceToBudget(raw, Math.max(0, maxUnits), useBytes);
	return `${sliceToBudget(raw, maxUnits - suffixSize, useBytes)}${TRUNC_SUFFIX}`;
}

function formatResultBody(
	item: CollectedNativeEvent,
	extraCap: number,
	maxPerEventUnits: number,
	useBytes: boolean,
): string {
	const tag = statusTag(item.event);
	if (item.rawBody.length === 0) return tag;
	const maxSnippet = Math.min(maxPerEventUnits - tag.length - 1, extraCap - 1);
	if (maxSnippet <= 0) return tag;
	let snippet = clampBody(item.rawBody, maxSnippet, useBytes);
	// Also stay within Pi's 2,000-char `serializeConversation` result cap so Pi never appends its own marker.
	const maxCharSnippet = PI_SERIALIZE_RESULT_CAP - tag.length - 1;
	if (snippet.length > maxCharSnippet) {
		snippet = clampBody(snippet, maxCharSnippet, false);
	}
	return `${tag}\n${snippet}`;
}

/** Select a strictly contiguous newest suffix of `items` whose exact serialized
 *  notes + tool calls + minimum terminal status markers fit within `budget`. */
function selectContiguousSuffix(
	items: readonly CollectedNativeEvent[],
	budget: number,
	useBytes: boolean,
	hasSplitRange: boolean,
): BucketSelection {
	if (items.length === 0) return { kept: [], omitted: [], budget };
	if (budget < NOTE_PREFIX_CHARS + PART_SEP_CHARS + 16) {
		return { kept: [], omitted: [...items], budget: 0 };
	}

	const minItemCost = (item: CollectedNativeEvent): number => item.callOverhead + statusTag(item.event).length;
	const allPostCutSame = hasSplitRange && items.some((c) => c.zone === "postCutSameTurn");
	const allPostCutOther = items.some((c) => c.zone === "postCutOtherTurns");
	const allNotesSize =
		(allPostCutSame ? noteSerializedSize(POST_CUT_SAME_HEADER, useBytes) : 0) +
		(allPostCutOther ? noteSerializedSize(POST_CUT_OTHER_HEADER, useBytes) : 0);
	const allMinCost = items.reduce((sum, item) => sum + minItemCost(item), 0);

	if (allNotesSize + allMinCost <= budget) {
		return { kept: [...items], omitted: [], budget };
	}

	const omittedByTool = new Map<string, number>();
	let omittedFailed = 0;
	for (const item of items) {
		omittedByTool.set(item.toolName, (omittedByTool.get(item.toolName) ?? 0) + 1);
		if (item.event.status === "failed") omittedFailed += 1;
	}

	let startIdx = items.length;
	let suffixMinCost = 0;
	let suffixPostCutSame: boolean = false;
	let suffixPostCutOther: boolean = false;

	for (let i = items.length - 1; i >= 1; i--) {
		const item = items[i]!;
		const prevToolCount = omittedByTool.get(item.toolName) ?? 0;
		omittedByTool.set(item.toolName, Math.max(0, prevToolCount - 1));
		const nextOmittedFailed = omittedFailed - (item.event.status === "failed" ? 1 : 0);
		const nextKeptCount = items.length - i;
		const nextSuffixMinCost = suffixMinCost + minItemCost(item);
		const nextPostCutSame: boolean = suffixPostCutSame || (hasSplitRange && item.zone === "postCutSameTurn");
		const nextPostCutOther: boolean = suffixPostCutOther || item.zone === "postCutOtherTurns";

		const note = formatOverflowNoteFromCounts(i, omittedByTool, nextOmittedFailed, nextKeptCount);
		const candidateTotal =
			noteSerializedSize(note, useBytes) +
			(nextPostCutSame ? noteSerializedSize(POST_CUT_SAME_HEADER, useBytes) : 0) +
			(nextPostCutOther ? noteSerializedSize(POST_CUT_OTHER_HEADER, useBytes) : 0) +
			nextSuffixMinCost;

		if (candidateTotal <= budget) {
			startIdx = i;
			omittedFailed = nextOmittedFailed;
			suffixMinCost = nextSuffixMinCost;
			suffixPostCutSame = nextPostCutSame;
			suffixPostCutOther = nextPostCutOther;
		} else {
			break;
		}
	}

	return {
		kept: items.slice(startIdx),
		omitted: items.slice(0, startIdx),
		budget,
	};
}

function buildOverflowNoteForBucket(
	selection: BucketSelection,
	useBytes: boolean,
): string | undefined {
	if (selection.omitted.length === 0 || selection.budget === 0) return undefined;
	const omittedByTool = new Map<string, number>();
	let omittedFailed = 0;
	for (const item of selection.omitted) {
		omittedByTool.set(item.toolName, (omittedByTool.get(item.toolName) ?? 0) + 1);
		if (item.event.status === "failed") omittedFailed += 1;
	}
	let note = formatOverflowNoteFromCounts(
		selection.omitted.length,
		omittedByTool,
		omittedFailed,
		selection.kept.length,
	);
	if (selection.kept.length === 0 && noteSerializedSize(note, useBytes) > selection.budget) {
		note = sliceToBudget(note, Math.max(0, selection.budget - NOTE_PREFIX_CHARS - PART_SEP_CHARS), useBytes);
	}
	return note || undefined;
}

/** Replace `preparation`'s message arrays and `fileOps` with fresh copies that
 *  include persisted `agy-native-event` entries from `branchEntries` since the
 *  last compaction. Any projection from an earlier pass (on this object or a
 *  shallow/structured copy) is stripped first, so recomputation is idempotent.
 *  Returns counts of injected events, file-op paths added, and omitted events.
 *
 *  Uses standard Pi `assistant` (`toolCall`) + `toolResult` message shapes so
 *  both Pi's default `compact()` and custom `session_before_compact` extensions
 *  serialize them and extract `<read-files>` / `<modified-files>` automatically. */
export function injectNativeEventsForCompaction(
	preparation: CompactionPreparationLike,
	branchEntries: readonly BranchEntryLike[],
	opts: {
		maxTotalChars?: number;
		maxTotalBytes?: number;
		requestBudgetsBytes?: StreamJsonRequestBudgets;
		maxPerEventChars?: number;
	} = {},
): { injected: number; filesAdded: number; omitted: number } {
	const useBytes = opts.requestBudgetsBytes !== undefined || opts.maxTotalBytes !== undefined;
	const singleBudget =
		opts.maxTotalBytes !== undefined
			? Math.max(0, opts.maxTotalBytes)
			: Math.max(0, opts.maxTotalChars ?? MAX_NATIVE_COMPACTION_CHARS);
	const maxPerEventUnits = Math.min(
		PI_SERIALIZE_RESULT_CAP,
		Math.max(12, opts.maxPerEventChars ?? MAX_NATIVE_EVENT_OUTPUT_CHARS),
	);

	const { messages: workMessages, turnPrefix: workTurnPrefix, fileOps: workFileOps } =
		cloneAndStripInjectedNative(preparation);
	const { activeEntries, lastCompactionIdx, omittedIds } = buildActiveEntries(branchEntries);
	const boundaryStartActiveIdx = lastCompactionIdx >= 0 ? 1 : 0;

	const firstKeptActiveIdx = (() => {
		const idx = activeEntries.findIndex(
			(a, i) => i >= boundaryStartActiveIdx && a.entry.id === preparation.firstKeptEntryId,
		);
		return idx >= 0 ? idx : activeEntries.length;
	})();

	const useTurnPrefix = preparation.isSplitTurn && workTurnPrefix.length > 0;
	let turnStartActiveIdx = -1;
	if (useTurnPrefix) {
		for (let i = firstKeptActiveIdx - 1; i >= boundaryStartActiveIdx; i--) {
			if (isTurnStartActiveEntry(activeEntries[i]!.entry, omittedIds)) {
				turnStartActiveIdx = i;
				break;
			}
		}
	}
	const hasSplitRange = useTurnPrefix && turnStartActiveIdx >= boundaryStartActiveIdx;
	const historyEndActiveIdx = hasSplitRange ? turnStartActiveIdx : firstKeptActiveIdx;

	// Track whether a new turn starts inside the kept tail after firstKeptActiveIdx.
	let firstPostCutTurnStartActiveIdx = activeEntries.length;
	for (let i = firstKeptActiveIdx; i < activeEntries.length; i++) {
		if (isTurnStartActiveEntry(activeEntries[i]!.entry, omittedIds)) {
			firstPostCutTurnStartActiveIdx = i;
			break;
		}
	}

	const collected: CollectedNativeEvent[] = [];
	const seenIds = new Set<string>();

	for (const active of activeEntries) {
		// Only native events recorded strictly AFTER the last compaction entry are
		// unsummarized; older ones were already projected during that compaction.
		if (active.rawIndex <= lastCompactionIdx) continue;
		const { entry } = active;
		if (entry.type !== "custom" || entry.customType !== AGY_NATIVE_EVENT_TYPE) continue;
		if (!isNativeDisplayEvent(entry.data)) continue;
		if (typeof entry.id === "string" && entry.id.length > 0) {
			if (seenIds.has(entry.id)) continue;
			seenIds.add(entry.id);
		}
		const ev = entry.data;
		const { toolName, fileOp } = mapToolForCompaction(ev);

		let zone: CollectedNativeEvent["zone"];
		if (active.activeIndex < historyEndActiveIdx) {
			zone = "history";
		} else if (hasSplitRange && active.activeIndex < firstKeptActiveIdx) {
			zone = "turnPrefix";
		} else if (hasSplitRange && active.activeIndex < firstPostCutTurnStartActiveIdx) {
			zone = "postCutSameTurn";
		} else {
			zone = "postCutOtherTurns";
		}

		const args = buildToolArgs(ev);
		const argsStrSize = serializedArgsSize(args, useBytes);
		collected.push({
			activeIndex: active.activeIndex,
			rawIndex: active.rawIndex,
			timestamp: parseTimestamp(entry.timestamp),
			event: ev,
			zone,
			toolName,
			fileOp,
			args,
			argsStrSize,
			callOverhead: callOverheadFromSizes(measureText(toolName, useBytes), argsStrSize),
			rawBody: rawEventBody(ev),
		});
	}

	// Select kept vs omitted items. Under `requestBudgetsBytes` (stream-json),
	// history and split-turn prefix are separate CLI requests, so each gets its
	// own independent budget; otherwise a single shared budget applies.
	let historySelection: BucketSelection;
	let prefixSelection: BucketSelection;
	let unifiedSelection: BucketSelection | undefined;

	if (opts.requestBudgetsBytes) {
		const historyItems = collected.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns");
		const prefixItems = collected.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn");
		historySelection = selectContiguousSuffix(
			historyItems,
			Math.max(0, opts.requestBudgetsBytes.historyBytes),
			true,
			false,
		);
		prefixSelection = selectContiguousSuffix(
			prefixItems,
			Math.max(0, opts.requestBudgetsBytes.turnPrefixBytes),
			true,
			hasSplitRange,
		);
	} else {
		unifiedSelection = selectContiguousSuffix(collected, singleBudget, useBytes, hasSplitRange);
		historySelection = {
			kept: unifiedSelection.kept.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns"),
			omitted: unifiedSelection.omitted.filter((c) => c.zone === "history" || c.zone === "postCutOtherTurns"),
			budget: unifiedSelection.budget,
		};
		prefixSelection = {
			kept: unifiedSelection.kept.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn"),
			omitted: unifiedSelection.omitted.filter((c) => c.zone === "turnPrefix" || c.zone === "postCutSameTurn"),
			budget: unifiedSelection.budget,
		};
	}

	const kept = unifiedSelection
		? unifiedSelection.kept
		: [...historySelection.kept, ...prefixSelection.kept].sort((a, b) => a.activeIndex - b.activeIndex);
	const omitted = unifiedSelection
		? unifiedSelection.omitted
		: [...historySelection.omitted, ...prefixSelection.omitted].sort((a, b) => a.activeIndex - b.activeIndex);

	// Each projected native file operation adds its path verbatim to the
	// matching `fileOps` set. Successful edits/writes omitted by budget still
	// add their path so Pi's exact-match `computeFileLists()` drops it from
	// read-only; omitted reads add nothing.
	const delta: FileOpsDelta = { added: emptyFileOps(), emitted: emptyFileOps() };
	const addFileOp = (item: CollectedNativeEvent, emitted: boolean): void => {
		const p = item.event.path;
		if (!item.fileOp || !p) return;
		if (emitted) delta.emitted[item.fileOp].add(p);
		if (workFileOps[item.fileOp].has(p)) return;
		workFileOps[item.fileOp].add(p);
		delta.added[item.fileOp].add(p);
	};
	for (const item of kept) addFileOp(item, true);
	for (const item of omitted) {
		if (item.fileOp === "edited" || item.fileOp === "written") addFileOp(item, false);
	}
	const filesAdded = delta.added.read.size + delta.added.written.size + delta.added.edited.size;
	const postCutSameHeader =
		hasSplitRange && prefixSelection.kept.some((c) => c.zone === "postCutSameTurn")
			? POST_CUT_SAME_HEADER
			: undefined;
	const postCutOtherHeader = historySelection.kept.some((c) => c.zone === "postCutOtherTurns")
		? POST_CUT_OTHER_HEADER
		: undefined;

	const projId = allocateProjectionId();
	let seq = 0;
	const makeMessageBuilder = (
		bucketKept: readonly CollectedNativeEvent[],
		bucketBudget: number,
		bucketNotes: ReadonlyArray<string | undefined>,
	) => {
		const notesSize = bucketNotes.reduce((sum, n) => sum + (n ? noteSerializedSize(n, useBytes) : 0), 0);
		const minItemsSize = bucketKept.reduce((sum, item) => sum + item.callOverhead + statusTag(item.event).length, 0);
		let remainingExtraBudget = Math.max(0, bucketBudget - notesSize - minItemsSize);
		let remainingWithBody = bucketKept.filter((c) => c.rawBody.length > 0).length;

		return (item: CollectedNativeEvent): [AssistantMessage, ToolResultMessage] => {
			const callId = `${AGY_NATIVE_TOOL_CALL_PREFIX}${projId}_${++seq}`;
			const tag = statusTag(item.event);
			let body = tag;
			if (item.rawBody.length > 0) {
				const share = remainingWithBody > 0 ? Math.floor(remainingExtraBudget / remainingWithBody) : 0;
				remainingWithBody = Math.max(0, remainingWithBody - 1);
				body = formatResultBody(item, share, maxPerEventUnits, useBytes);
				const extraUsed = Math.max(0, measureText(body, useBytes) - tag.length);
				remainingExtraBudget = Math.max(0, remainingExtraBudget - extraUsed);
			}
			const assistantMsg: AssistantMessage = {
				role: "assistant",
				content: [
					{
						type: "toolCall",
						id: callId,
						name: item.toolName,
						arguments: item.args,
					},
				],
				api: "agy-bridge",
				provider: "antigravity",
				model: `${AGY_NATIVE_MODEL_PREFIX}${projId}`,
				usage: zeroUsage(),
				stopReason: "toolUse",
				timestamp: item.timestamp,
			};
			const toolResultMsg: ToolResultMessage = {
				role: "toolResult",
				toolCallId: callId,
				toolName: item.toolName,
				content: [{ type: "text", text: body }],
				isError: item.event.status === "failed",
				timestamp: item.timestamp,
			};
			return [assistantMsg, toolResultMsg];
		};
	};

	let buildHistoryMessages: (item: CollectedNativeEvent) => [AssistantMessage, ToolResultMessage];
	let buildPrefixMessages: (item: CollectedNativeEvent) => [AssistantMessage, ToolResultMessage];
	let historyOverflowNote: string | undefined;
	let prefixOverflowNote: string | undefined;

	if (unifiedSelection) {
		const unifiedOverflow = buildOverflowNoteForBucket(unifiedSelection, useBytes);
		const overflowInHistory =
			Boolean(unifiedOverflow) &&
			(unifiedSelection.omitted[0]?.zone === "history" ||
				unifiedSelection.omitted[0]?.zone === "postCutOtherTurns" ||
				!hasSplitRange);
		if (overflowInHistory) historyOverflowNote = unifiedOverflow;
		else prefixOverflowNote = unifiedOverflow;

		const sharedBuilder = makeMessageBuilder(unifiedSelection.kept, unifiedSelection.budget, [
			unifiedOverflow,
			postCutSameHeader,
			postCutOtherHeader,
		]);
		buildHistoryMessages = sharedBuilder;
		buildPrefixMessages = sharedBuilder;
	} else {
		historyOverflowNote = buildOverflowNoteForBucket(historySelection, useBytes);
		prefixOverflowNote = buildOverflowNoteForBucket(prefixSelection, useBytes);
		buildHistoryMessages = makeMessageBuilder(historySelection.kept, historySelection.budget, [
			historyOverflowNote,
			postCutOtherHeader,
		]);
		buildPrefixMessages = makeMessageBuilder(prefixSelection.kept, prefixSelection.budget, [
			prefixOverflowNote,
			postCutSameHeader,
		]);
	}

	const byActiveIndex = new Map<number, CollectedNativeEvent>();
	for (const item of kept) byActiveIndex.set(item.activeIndex, item);

	const interleaveZone = (
		target: unknown[],
		zoneStart: number,
		zoneEnd: number,
		zone: "history" | "turnPrefix",
		buildFn: (item: CollectedNativeEvent) => [AssistantMessage, ToolResultMessage],
		leadingNote?: string,
	): void => {
		const hasZoneItems = kept.some((c) => c.zone === zone);
		if (!hasZoneItems && !leadingNote) return;
		const { byZoneIndex, trailing } = anchorMessagesToProjectedEntries(
			activeEntries,
			zoneStart,
			zoneEnd,
			target,
		);
		const out: unknown[] = [];
		let noteEmitted = !leadingNote;
		for (let i = zoneStart; i < zoneEnd; i++) {
			const anchored = byZoneIndex.get(i);
			if (anchored) {
				out.push(...anchored);
				continue;
			}
			const active = activeEntries[i]!;
			const item = byActiveIndex.get(active.activeIndex);
			if (item && item.zone === zone) {
				if (!noteEmitted && leadingNote) {
					out.push(noteMessage(leadingNote, item.timestamp, projId));
					noteEmitted = true;
				}
				out.push(...buildFn(item));
			}
		}
		if (trailing.length > 0) out.push(...trailing);
		if (!noteEmitted && leadingNote) {
			out.push(noteMessage(leadingNote, kept[0]?.timestamp ?? 0, projId));
		}
		target.splice(0, target.length, ...out);
	};

	// History zone + post-cut other turns
	let historyOverflowEmitted = !historyOverflowNote;
	const histLeading =
		!historyOverflowEmitted && historySelection.kept.some((c) => c.zone === "history")
			? historyOverflowNote
			: undefined;
	if (histLeading) historyOverflowEmitted = true;
	interleaveZone(
		workMessages,
		boundaryStartActiveIdx,
		historyEndActiveIdx,
		"history",
		buildHistoryMessages,
		histLeading,
	);

	const postCutOther = historySelection.kept.filter((c) => c.zone === "postCutOtherTurns");
	if (postCutOther.length > 0) {
		if (!historyOverflowEmitted && historyOverflowNote) {
			workMessages.push(noteMessage(historyOverflowNote, postCutOther[0]!.timestamp, projId));
			historyOverflowEmitted = true;
		}
		if (postCutOtherHeader) {
			workMessages.push(noteMessage(postCutOtherHeader, postCutOther[0]!.timestamp, projId));
		}
		for (const item of postCutOther) {
			workMessages.push(...buildHistoryMessages(item));
		}
	}
	if (!historyOverflowEmitted && historyOverflowNote) {
		workMessages.push(noteMessage(historyOverflowNote, historySelection.omitted[0]?.timestamp ?? 0, projId));
	}

	// Turn-prefix zone + post-cut same turn
	if (hasSplitRange) {
		let prefixOverflowEmitted = !prefixOverflowNote;
		const prefixLeading =
			!prefixOverflowEmitted && prefixSelection.kept.some((c) => c.zone === "turnPrefix")
				? prefixOverflowNote
				: undefined;
		if (prefixLeading) prefixOverflowEmitted = true;
		interleaveZone(
			workTurnPrefix,
			turnStartActiveIdx,
			firstKeptActiveIdx,
			"turnPrefix",
			buildPrefixMessages,
			prefixLeading,
		);

		const postCutSame = prefixSelection.kept.filter((c) => c.zone === "postCutSameTurn");
		if (postCutSame.length > 0) {
			if (!prefixOverflowEmitted && prefixOverflowNote) {
				workTurnPrefix.push(noteMessage(prefixOverflowNote, postCutSame[0]!.timestamp, projId));
				prefixOverflowEmitted = true;
			}
			if (postCutSameHeader) {
				workTurnPrefix.push(noteMessage(postCutSameHeader, postCutSame[0]!.timestamp, projId));
			}
			for (const item of postCutSame) {
				workTurnPrefix.push(...buildPrefixMessages(item));
			}
		}
		if (!prefixOverflowEmitted && prefixOverflowNote) {
			workTurnPrefix.push(noteMessage(prefixOverflowNote, prefixSelection.omitted[0]?.timestamp ?? 0, projId));
		}
	}

	if (rememberProjectionDelta(projId, delta)) {
		(workFileOps as TaggedFileOps)[AGY_FILE_OPS_PROVENANCE_KEY] = projId;
	}
	preparation.messagesToSummarize = workMessages;
	preparation.turnPrefixMessages = workTurnPrefix;
	preparation.fileOps = workFileOps;

	return { injected: kept.length, filesAdded, omitted: omitted.length };
}
