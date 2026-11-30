import assert from "node:assert/strict";
import { test, vi } from "vitest";
import type { AcpPermissionRequest } from "../src/acp/connection.js";
import { askAcpPermission } from "../src/acp/permission-dialog.js";

// A cancelled ACP permission request (turn preempted, park timeout,
// connection death) must not keep its dialog open or hold the shared dialog
// lock: the next turn's dialogs would queue behind a dead conversation.

const request = (title: string): AcpPermissionRequest => ({
	options: [
		{ optionId: "allow", kind: "allow_once", name: "Allow" },
		{ optionId: "deny", kind: "reject_once", name: "Deny" },
	],
	toolCall: { title },
});

// Mirrors Pi's ui.select contract: an aborted signal dismisses the dialog
// and resolves undefined.
function fakeUi() {
	const calls: string[] = [];
	const shown: Array<{ title: string; answer: (label: string) => void }> = [];
	const ui = {
		select: (title: string, _options: string[], opts?: { signal?: AbortSignal }) =>
			new Promise<string | undefined>((resolve) => {
				calls.push(title);
				if (opts?.signal?.aborted) return resolve(undefined);
				opts?.signal?.addEventListener("abort", () => resolve(undefined), { once: true });
				shown.push({ title, answer: resolve });
			}),
	};
	return { ui, calls, shown };
}

test("cancelling an open permission request dismisses its dialog and releases the lock", async () => {
	const { ui, shown } = fakeUi();
	const stale = new AbortController();
	const first = askAcpPermission(ui, request("stale"), stale.signal);
	const next = askAcpPermission(ui, request("next"), new AbortController().signal);
	await vi.waitFor(() => assert.equal(shown.length, 1));

	stale.abort();
	assert.equal(await first, undefined);
	await vi.waitFor(() => assert.equal(shown.length, 2));
	assert.equal(shown[1]!.title, "agy requests: next");
	shown[1]!.answer("Allow");
	assert.equal(await next, "allow");
});

test("a permission request cancelled while queued never shows its dialog", async () => {
	const { ui, calls, shown } = fakeUi();
	const first = askAcpPermission(ui, request("first"), new AbortController().signal);
	const queued = new AbortController();
	const stale = askAcpPermission(ui, request("stale"), queued.signal);
	const after = askAcpPermission(ui, request("after"), new AbortController().signal);
	await vi.waitFor(() => assert.equal(shown.length, 1));

	queued.abort();
	shown[0]!.answer("Deny");
	assert.equal(await first, "deny");
	assert.equal(await stale, undefined);
	await vi.waitFor(() => assert.equal(shown.length, 2));
	assert.deepEqual(calls, ["agy requests: first", "agy requests: after"]);
	shown[1]!.answer("Allow");
	assert.equal(await after, "allow");
});
