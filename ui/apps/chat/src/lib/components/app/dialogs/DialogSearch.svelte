<script lang="ts">
	// Search the chats: titles and text, by zn (GET /zinc/conversations?q=); the recent ones
	// while nothing is typed.
	import * as Dialog from '#lib/llama-ui/components/ui/dialog/index.ts';
	import { ArrowDown, ArrowLeft, ArrowUp, ChevronDown, CornerDownLeft, Loader2, MessageSquare, X } from '@lucide/svelte';
	import { ActionIcon, KeyboardShortcutInfo } from '#lib/components/app/index.ts';
	import { ICON_CLASS_DEFAULT, ICON_CLASS_SM, ICON_CLASS_XS, SIDEBAR_ACTIONS_ITEMS } from '#lib/constants/index.ts';
	import { KeyboardKey, SidebarAction } from '#lib/enums/index.ts';
	import { RouterService } from '#lib/services/router.service.ts';
	import { conversationsStore, deviceStore } from '#lib/stores/index.ts';
	import type { DatabaseConversation } from '#lib/types/index.ts';
	import { formatRelativeTime, isIMEComposing } from '#lib/utils/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import type { Component } from 'svelte';

	interface Props {
		open?: boolean;
		/** a sidebar action picked here (New, Settings), as upstream's Actions section */
		onAction?: (action: SidebarAction) => void;
	}

	let { onAction, open = $bindable(false) }: Props = $props();

	// upstream's sections: chats (four, then Show more) and the sidebar's actions
	const SECTION_LIMIT = 4;
	type Entry = { icon: Component; id: string; keys?: string[]; label: string; meta?: string; run: () => void };
	let expanded = $state(false);

	let query = $state('');
	let highlighted = $state(0);
	let loading = $state(false);
	let inputRef: HTMLInputElement | undefined = $state();
	let timer: ReturnType<typeof setTimeout> | undefined;

	let chats = $derived<DatabaseConversation[]>(
		query.trim() ? conversationsStore.searchResults : conversationsStore.conversations.slice(0, 12)
	);
	let chatEntries = $derived<Entry[]>(
		chats.slice(0, expanded ? chats.length : SECTION_LIMIT).map((c) => ({
			icon: MessageSquare,
			id: c.id,
			label: c.name || 'New chat',
			meta: formatRelativeTime(c.lastModified),
			run: () => openChat(c.id)
		}))
	);
	let actionEntries = $derived<Entry[]>(
		expanded
			? []
			: SIDEBAR_ACTIONS_ITEMS.filter((i) => i.action && i.action !== SidebarAction.SEARCH)
					.map((i) => ({ icon: i.icon, id: `action-${i.action}`, keys: i.keys, label: i.tooltip, run: () => runAction(i.action!) }))
					.filter((e) => e.label.toLowerCase().includes(query.trim().toLowerCase()))
	);
	let sections = $derived(
		[
			{ entries: chatEntries, hasMore: !expanded && chats.length > SECTION_LIMIT, id: 'chats', title: query.trim() ? 'Chats' : 'Recents' },
			{ entries: actionEntries, hasMore: false, id: 'actions', title: 'Actions' }
		].filter((x) => x.entries.length)
	);
	let results = $derived(sections.flatMap((x) => x.entries));
	let activeIndex = $derived(Math.min(highlighted, Math.max(results.length - 1, 0)));

	function runAction(action: SidebarAction) {
		open = false;
		query = '';
		onAction?.(action);
	}

	function search() {
		highlighted = 0;
		expanded = false;
		clearTimeout(timer);
		if (!query.trim()) return;
		loading = true;
		timer = setTimeout(async () => {
			await conversationsStore.loadConversations(query);
			loading = false;
		}, 200);
	}

	function openChat(id: string) {
		open = false;
		query = '';
		void goto(RouterService.chat(id));
	}

	function handleKeydown(event: KeyboardEvent) {
		if (isIMEComposing(event)) return;
		if (event.key === KeyboardKey.ARROW_DOWN) highlighted = Math.min(activeIndex + 1, results.length - 1);
		else if (event.key === KeyboardKey.ARROW_UP) highlighted = Math.max(activeIndex - 1, 0);
		else if (event.key === KeyboardKey.ENTER && results[activeIndex]) results[activeIndex].run();
		else return;
		event.preventDefault();
	}
</script>

{#snippet hint(label: string, keys: (string | Component)[])}
	<span class="flex items-center gap-1.5">
		{label}

		<span class="flex items-center gap-1">
			{#each keys as Key, index (index)}
				<kbd
					class="inline-flex h-5 min-w-5 items-center justify-center rounded border border-border/60 px-1 font-sans text-caption"
				>
					{#if typeof Key === 'string'}
						{Key}
					{:else}
						<Key class={ICON_CLASS_XS} />
					{/if}
				</kbd>
			{/each}
		</span>
	</span>
{/snippet}

<!-- like every dialog, a phone shows it full screen -->
<Dialog.Root bind:open>
	<Dialog.Content
		class="top-[12%] flex h-[min(36rem,76dvh)]! w-full max-w-3xl! md:w-[calc(100%-2rem)] translate-y-0 flex-col gap-0 overflow-hidden rounded-xl p-0"
		onOpenAutoFocus={(event) => {
			event.preventDefault();
			inputRef?.focus();
		}}
	>
		<Dialog.Title class="sr-only">Search</Dialog.Title>

		<div class="border-b border-border/30 px-4 py-3 dark:border-border/20">
			<div class="flex items-center gap-2">
				<input
					bind:this={inputRef}
					bind:value={query}
					aria-controls="search-results"
					autocomplete="off"
					class="h-10 min-w-0 flex-1 border-0 bg-transparent px-1 text-title font-normal outline-none placeholder:text-muted-foreground focus:outline-none focus-visible:ring-0"
					oninput={search}
					onkeydown={handleKeydown}
					placeholder="Search"
					spellcheck={false}
				/>

				<ActionIcon
					ariaLabel="Close search"
					class="size-8 shrink-0 text-muted-foreground"
					icon={X}
					iconSize={ICON_CLASS_DEFAULT}
					onclick={() => (open = false)}
				/>
			</div>
		</div>

		<div class="min-h-0 flex-1 overflow-y-auto p-2" id="search-results" role="listbox">
			{#if expanded}
				<!-- the other categories are a click away again -->
				<button
					class="mb-1 flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground max-md:rounded-xl max-md:py-3 max-md:text-body"
					onclick={() => ((expanded = false), (highlighted = 0))}
					type="button"
				>
					<ArrowLeft class="{ICON_CLASS_DEFAULT} shrink-0" />
					<span class="min-w-0 flex-1 truncate">All results</span>
				</button>
			{/if}

			{#each sections as section, sectionIndex (section.id)}
				{@const offset = sections.slice(0, sectionIndex).reduce((n, x) => n + x.entries.length, 0)}
				<div class="flex flex-col gap-0.5 {sectionIndex > 0 ? 'mt-3' : ''}" role="group">
					<p class="flex items-center gap-1.5 px-2.5 pt-1 pb-1.5 text-label-sm text-muted-foreground">
						{section.title}
						{#if loading && section.id === 'chats'}
							<Loader2 aria-label="Searching" class="{ICON_CLASS_XS} animate-spin" />
						{/if}
					</p>

					{#each section.entries as entry, entryIndex (entry.id)}
						{@const index = offset + entryIndex}
						{@const isActive = index === activeIndex && !deviceStore.isMobile}
						<button
							aria-selected={isActive}
							class="flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm transition-colors max-md:rounded-xl max-md:py-3 max-md:text-body {isActive
								? 'bg-accent text-accent-foreground'
								: ''}"
							onclick={entry.run}
							onmousemove={() => (highlighted = index)}
							role="option"
							tabindex={-1}
							type="button"
						>
							<entry.icon class="{ICON_CLASS_DEFAULT} shrink-0 text-muted-foreground" />
							<span class="min-w-0 flex-1 truncate">{entry.label}</span>
							{#if entry.meta}
								<span class="max-w-2/5 shrink-0 truncate text-caption text-muted-foreground">{entry.meta}</span>
							{/if}
							{#if entry.keys && !deviceStore.isMobile}
								<KeyboardShortcutInfo class="opacity-100" keys={entry.keys} />
							{/if}
							<CornerDownLeft
								class="{ICON_CLASS_SM} shrink-0 max-md:hidden text-muted-foreground {isActive
									? 'opacity-100'
									: 'opacity-0'}"
							/>
						</button>
					{/each}

					{#if section.hasMore}
						<button
							class="mt-0.5 flex w-full cursor-pointer items-center gap-2.5 rounded-md px-2.5 py-2 text-left text-body-sm text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground max-md:rounded-xl max-md:py-3 max-md:text-body"
							onclick={() => ((expanded = true), (highlighted = 0))}
							type="button"
						>
							<ChevronDown class="{ICON_CLASS_DEFAULT} shrink-0" />
							<span class="min-w-0 flex-1 truncate">Show more</span>
						</button>
					{/if}
				</div>
			{:else}
				<p class="px-3 py-12 text-center text-body-sm text-muted-foreground">
					{query.trim() ? 'No results' : 'No chats yet'}
				</p>
			{/each}
		</div>

		<div
			class="flex items-center gap-5 border-t border-border/30 px-4 py-2.5 text-caption text-muted-foreground max-md:hidden dark:border-border/20"
		>
			{@render hint('Close', ['Esc'])}
			{@render hint('Navigate', [ArrowUp, ArrowDown])}
			<span class="ml-auto">{@render hint('Open', [CornerDownLeft])}</span>
		</div>
	</Dialog.Content>
</Dialog.Root>
