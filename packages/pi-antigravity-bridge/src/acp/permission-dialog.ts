// Human dialog for ACP session/request_permission.

import type { ExtensionUIContext } from "@earendil-works/pi-coding-agent";
import { withDialogLock } from "../dialog-lock.js";
import type { AcpPermissionRequest } from "./connection.js";

/** Ask the human to pick one of the request's options under the shared
 *  dialog lock. `signal` aborts when the request was answered without the
 *  human (turn preempted, park timeout, connection death): a queued request
 *  then skips its dialog and an open one is dismissed, so a dead request
 *  never holds the lock. Returns the chosen optionId, or undefined to deny. */
export async function askAcpPermission(
	ui: Pick<ExtensionUIContext, "select">,
	req: AcpPermissionRequest,
	signal: AbortSignal,
): Promise<string | undefined> {
	return await withDialogLock(async () => {
		if (signal.aborted) return undefined;
		const labels = req.options.map((o) => o.name ?? o.kind ?? o.optionId ?? "?");
		const title = req.toolCall?.title ? `agy requests: ${req.toolCall.title}` : "agy requests permission";
		const picked = await ui.select(title, labels, { signal });
		if (picked === undefined) return undefined;
		const idx = labels.indexOf(picked);
		return idx >= 0 ? (req.options[idx]?.optionId ?? undefined) : undefined;
	});
}
