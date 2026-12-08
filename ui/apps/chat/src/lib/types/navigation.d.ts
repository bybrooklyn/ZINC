import type { MenuKind, SidebarAction } from '#lib/enums/index.ts';
import type { ResolvedPathname } from '$app/types';
import type { Component, Snippet } from 'svelte';

export interface DesktopIconStripItem {
	icon: Component;
	tooltip: string;
	/** A page of the app, from `resolve()` */
	route?: ResolvedPathname;
	/** Custom action handled by the sidebar, e.g. opening a new-chat tab */
	action?: SidebarAction;
	activeRouteId?: string;
	activeRoutePrefix?: string;
	activeUrlIncludes?: string;
	keys?: string[];
}

export interface MenuAction {
	icon: Component;
	label: string;
	onclick: (event: Event) => void;
	submenu?: Snippet<[{ close: () => void; kind: MenuKind }]>;
	variant?: 'default' | 'destructive';
	disabled?: boolean;
	/** Shown on hover, e.g. why a disabled action is not available. */
	tooltip?: string;
	shortcut?: string[];
	/** Draw a separator above this action. */
	separator?: boolean;
}
