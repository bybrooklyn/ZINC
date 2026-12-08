<script lang="ts">
	import MenuActionsList from './MenuActionsList.svelte';
	import * as ContextMenu from '#lib/llama-ui/components/ui/context-menu/index.ts';
	import { MenuKind } from '#lib/enums/index.ts';
	import { deviceStore } from '#lib/stores/index.ts';
	import type { MenuAction } from '#lib/types/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		actions: MenuAction[];
		children: Snippet;
		/** Leave right-click to the browser, e.g. while the item is being selected. */
		disabled?: boolean;
		open?: boolean;
	}

	let { actions, children, disabled = false, open = $bindable(false) }: Props = $props();
</script>

<ContextMenu.Root bind:open>
	<ContextMenu.Trigger class="contents" disabled={disabled || deviceStore.isMobile}>
		{@render children()}
	</ContextMenu.Trigger>

	<ContextMenu.Content class="z-999999 w-48">
		<MenuActionsList {actions} kind={MenuKind.CONTEXT} onClose={() => (open = false)} />
	</ContextMenu.Content>
</ContextMenu.Root>
