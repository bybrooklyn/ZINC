/**
 * uiStore - app-wide UI state: the sidebar (open, width, folded sections), the composer, and
 * the conversation rename and delete dialogs the sidebar hosts.
 */
import {
	SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY,
	SIDEBAR_EXPANDED_LOCALSTORAGE_KEY,
	SIDEBAR_MAX_WIDTH,
	SIDEBAR_MIN_WIDTH,
	SIDEBAR_WIDTH_LOCALSTORAGE_KEY
} from '#lib/constants/index.ts';
import type { SidebarAction } from '#lib/enums/index.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { remToPx } from '#lib/utils/css.ts';
import { browser } from '$app/env';
import { SvelteSet } from 'svelte/reactivity';

function loadCollapsedSidebarSections(): SvelteSet<string> {
	if (!browser) return new SvelteSet<string>();

	try {
		const parsed = JSON.parse(localStorage.getItem(SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY) ?? '[]');

		return new SvelteSet(Array.isArray(parsed) ? parsed.filter((id) => typeof id === 'string') : []);
	} catch {
		return new SvelteSet<string>();
	}
}

class UiStore {
	collapsedSidebarSections = loadCollapsedSidebarSections();
	composerFocusRequested = $state(false);
	conversationDeleteId = $state<string | null>(null);
	conversationRenameId = $state<string | null>(null);
	expandedSidebarSections = new SvelteSet<string>();
	isComposerExpanded = $state(false);
	isSidebarResizing = $state(false);
	sidebarWidth = $state<number | null>(this.loadSidebarWidth());

	#isSidebarExpanded = $state(this.loadSidebarExpanded());

	get isSidebarExpanded(): boolean {
		return this.#isSidebarExpanded;
	}

	set isSidebarExpanded(expanded: boolean) {
		this.#isSidebarExpanded = expanded;

		if (!browser || deviceStore.isMobile) return;

		localStorage.setItem(SIDEBAR_EXPANDED_LOCALSTORAGE_KEY, String(expanded));
	}

	isSidebarActionShown(_action: SidebarAction | undefined): boolean {
		return true;
	}

	isSidebarSectionExpanded(id: string): boolean {
		return this.expandedSidebarSections.has(id);
	}

	isSidebarSectionOpen(id: string): boolean {
		return !this.collapsedSidebarSections.has(id);
	}

	openConversationDelete(conversationId: string): void {
		this.conversationDeleteId = conversationId;
	}

	openConversationRename(conversationId: string): void {
		this.conversationRenameId = conversationId;
	}

	requestComposerFocus(): void {
		this.composerFocusRequested = true;
	}

	setSidebarWidth(width: number | null): void {
		this.sidebarWidth = width;

		if (!browser) return;

		if (width === null) localStorage.removeItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY);
		else localStorage.setItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY, String(width));
	}

	toggleSidebarSection(id: string): void {
		if (this.collapsedSidebarSections.has(id)) this.collapsedSidebarSections.delete(id);
		else this.collapsedSidebarSections.add(id);

		try {
			localStorage.setItem(
				SIDEBAR_COLLAPSED_SECTIONS_LOCALSTORAGE_KEY,
				JSON.stringify([...this.collapsedSidebarSections])
			);
		} catch {
			// storage full or off: the fold lasts for this visit
		}
	}

	toggleSidebarSectionExpanded(id: string): void {
		if (this.expandedSidebarSections.has(id)) this.expandedSidebarSections.delete(id);
		else this.expandedSidebarSections.add(id);
	}

	private loadSidebarExpanded(): boolean {
		if (!browser || deviceStore.isMobile) return false;

		return localStorage.getItem(SIDEBAR_EXPANDED_LOCALSTORAGE_KEY) === 'true';
	}

	private loadSidebarWidth(): number | null {
		if (!browser) return null;

		const width = Number(localStorage.getItem(SIDEBAR_WIDTH_LOCALSTORAGE_KEY));

		if (!Number.isFinite(width) || width <= 0) return null;

		return Math.round(Math.min(remToPx(SIDEBAR_MAX_WIDTH), Math.max(remToPx(SIDEBAR_MIN_WIDTH), width)));
	}
}

export const uiStore = new UiStore();
