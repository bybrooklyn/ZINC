import type { RouteId } from '$app/types';

export const ROUTES = {
	/** A conversation. */
	CHAT: '/(chat)/chat/[id]',
	/** Models manager. */
	/** Search — mobile-only full-page conversation search. */
	/** Settings - a page on a phone, a dialog elsewhere. */
	SETTINGS: '/settings',
	/** Root — start of the app. */
	START: '/(chat)'
} as const satisfies Record<string, RouteId>;
