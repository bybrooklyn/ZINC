<script lang="ts">
	import SidebarNavigationConversationItem from './SidebarNavigationConversationItem.svelte';
	import SidebarNavigationSectionHeading from './SidebarNavigationSectionHeading.svelte';
	import SidebarNavigationShowMore from './SidebarNavigationShowMore.svelte';
	import * as Collapsible from '#lib/llama-ui/components/ui/collapsible/index.ts';
	import { MoreHorizontal, Upload } from '@lucide/svelte';
	import { ContextMenuActions, DropdownMenuActions } from '#lib/components/app/index.ts';
	import {
		SIDEBAR_ROW_SLIDE_MS,
		SIDEBAR_SECTION_IDS,
		SIDEBAR_SECTION_PREVIEW_COUNT,
		SIDEBAR_SHOW_MORE_ROW_CLASS
	} from '#lib/constants/index.ts';
	import { conversationsStore, deviceStore, uiStore } from '#lib/stores/index.ts';
	import type { DatabaseConversation, MenuAction } from '#lib/types/index.ts';
	import { importConversationFile } from '#lib/utils/index.ts';
	import { slide } from 'svelte/transition';

	interface Props {
		class: string;
		conversations: DatabaseConversation[];
		currentChatId: string | undefined;
		onSelect: (id: string) => void;
		onStop: (id: string) => void;
	}

	let { class: className, conversations, currentChatId, onSelect, onStop }: Props = $props();

	let recentMenuOpen = $state(false);
	let recentDropdownOpen = $state(false);
	let listMenuOpen = $state(false);

	// ZInC: the Recent heading's menu imports an exported chat (ours or upstream's) into zn
	const recentActions: MenuAction[] = $derived(
		conversationsStore.mode === 'full'
			? [{ icon: Upload, label: 'Import a chat', onclick: () => importConversationFile() }]
			: []
	);
	const recentLabel = 'Recent conversations';
	const id = SIDEBAR_SECTION_IDS.RECENT;

	let shown = $derived(
		uiStore.isSidebarSectionExpanded(id)
			? conversations
			: conversations.slice(0, SIDEBAR_SECTION_PREVIEW_COUNT)
	);
</script>

<!-- rows and headings open their own menus; anywhere else, down to the empty
     space under the last section, offers the same actions as the Recent heading -->
<ContextMenuActions bind:open={listMenuOpen} actions={recentActions}>
	<!-- a phone spaces its sections a little wider than the rows inside them -->
	<div class="flex flex-1 flex-col gap-7 md:gap-4">
		<div class="flex flex-col whitespace-nowrap {className}">
			<ContextMenuActions bind:open={recentMenuOpen} actions={recentActions}>
				<SidebarNavigationSectionHeading
					highlighted={recentMenuOpen || recentDropdownOpen}
					label={recentLabel}
					onToggle={() => uiStore.toggleSidebarSection(id)}
					open={uiStore.isSidebarSectionOpen(id)}
				>
					{#snippet trailing()}
						{#if recentActions.length}
							<!-- shown on hover, and always on a phone, which has none -->
							<div
								class="opacity-0 transition-opacity group-focus-within/heading:opacity-100 group-hover/heading:opacity-100 {recentDropdownOpen ||
								deviceStore.isMobile
									? 'opacity-100'
									: ''}"
							>
								<DropdownMenuActions
									bind:open={recentDropdownOpen}
									actions={recentActions}
									triggerIcon={MoreHorizontal}
									triggerTooltip="{recentLabel} actions"
								/>
							</div>
						{/if}
					{/snippet}
				</SidebarNavigationSectionHeading>
			</ContextMenuActions>

			<Collapsible.Root open={uiStore.isSidebarSectionOpen(id)}
				><Collapsible.Content>
					<ul class="flex w-full min-w-0 flex-col md:gap-0.5">
						{#each shown as conversation (conversation.id)}
							<li
								transition:slide={{ duration: SIDEBAR_ROW_SLIDE_MS }}
								class="group/item relative p-0"
							>
								<SidebarNavigationConversationItem
									{conversation}
									isActive={currentChatId === conversation.id}
									{onSelect}
									{onStop}
								/>
							</li>
						{/each}

						{#if conversations.length === 0}
							<li class="px-2 py-4 text-center">
								<p class="mb-4 p-4 text-body-sm text-muted-foreground">No conversations yet</p>
							</li>
						{/if}

						{#if conversations.length > SIDEBAR_SECTION_PREVIEW_COUNT}
							<!-- only an opened section is long enough for its row to need to stick -->
							<li class={uiStore.isSidebarSectionExpanded(id) ? SIDEBAR_SHOW_MORE_ROW_CLASS : 'p-0'}>
								<SidebarNavigationShowMore
									expanded={uiStore.isSidebarSectionExpanded(id)}
									onToggle={() => uiStore.toggleSidebarSectionExpanded(id)}
								/>
							</li>
						{/if}
					</ul>
				</Collapsible.Content></Collapsible.Root
			>
		</div>
	</div>
</ContextMenuActions>
