import { REPLACE_HISTORY_LINK_ATTRIBUTE } from '#lib/constants/index.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { goto as kitGoto } from '$app/navigation';

export function shouldReplaceHistory(): boolean {
	return deviceStore.isStandalone;
}

export function goto(...[url, options]: Parameters<typeof kitGoto>): ReturnType<typeof kitGoto> {
	return kitGoto(url, { ...options, replace: options?.replace ?? shouldReplaceHistory() });
}

/** Does the same for links: SvelteKit reads the option from <body> when no closer element sets it. */
export function syncLinkHistoryMode(): void {
	document.body.toggleAttribute(REPLACE_HISTORY_LINK_ATTRIBUTE, shouldReplaceHistory());
}
