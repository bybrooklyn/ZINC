<script lang="ts">
	import { Download, FileText, Pencil, Trash2 } from '@lucide/svelte';
	import {
		SHORTCUT_DELETE_CONVERSATION,
		SHORTCUT_EDIT_CONVERSATION,
		SHORTCUT_EXPORT_CONVERSATION
	} from '#lib/constants/index.ts';
	import { conversationsStore, uiStore } from '#lib/stores/index.ts';
	import type { DatabaseConversation, MenuAction } from '#lib/types/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		conversation: DatabaseConversation;
		/** The active conversation's menu shows the shortcuts, which act on it. */
		isActive?: boolean;
		/** Renders the menu that shows the actions. */
		children: Snippet<[MenuAction[]]>;
	}

	let { children, conversation, isActive = false }: Props = $props();

	// menus sit on clickable rows, so an action must not also click them
	function run(action: () => void) {
		return (event: Event) => {
			event.stopPropagation();
			action();
		};
	}

	// ZInC: a chat kept in zn can be renamed, exported and deleted; an old one shown without
	// the API only read
	let actions = $derived<MenuAction[]>(
		conversationsStore.mode !== 'full'
			? []
			: [
					{
						icon: Pencil,
						label: 'Edit',
						onclick: run(() => uiStore.openConversationRename(conversation.id)),
						shortcut: isActive ? SHORTCUT_EDIT_CONVERSATION : undefined
					},
					{
						icon: Download,
						label: 'Export',
						onclick: run(() => void conversationsStore.downloadConversation(conversation.id)),
						shortcut: isActive ? SHORTCUT_EXPORT_CONVERSATION : undefined
					},
					{
						icon: FileText,
						label: 'Export as Markdown',
						onclick: run(() => void conversationsStore.downloadConversation(conversation.id, 'md'))
					},
					{
						icon: Trash2,
						label: 'Delete',
						onclick: run(() => uiStore.openConversationDelete(conversation.id)),
						separator: true,
						shortcut: isActive ? SHORTCUT_DELETE_CONVERSATION : undefined,
						variant: 'destructive'
					}
				]
	);
</script>

{@render children(actions)}
