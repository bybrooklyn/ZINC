import type { RouteId } from '$app/types';

/**
 * Route ids of the app's pages, as `page.route.id` reports them. Navigate with
 * `resolve(ROUTES.MODELS)` from `$app/paths`, which checks the route exists and returns its URL
 * (`#/models` with the hash router); URLs with ids come from RouterService.
 */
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
