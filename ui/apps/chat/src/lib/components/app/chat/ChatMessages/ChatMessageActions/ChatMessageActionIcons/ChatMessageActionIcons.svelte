<script lang="ts">
	import { Copy, RefreshCw } from '@lucide/svelte';
	import { ActionIcon } from '#lib/components/app/index.ts';
	import { getChatMessageActionsContext } from '#lib/contexts/index.ts';

	interface Props {
		justify: 'start' | 'end';
		actionsPosition: 'left' | 'right';
		onRegenerate?: () => void;
	}

	// Under a message the actions are furniture: a size down from a button, quiet until the pointer
	// arrives, and a little further apart now that they carry no fill to separate them.
	const ACTION_ICON_PROPS = { class: 'size-5 text-muted-foreground hover:text-foreground' };

	let { actionsPosition, justify, onRegenerate }: Props = $props();

	const messageActions = getChatMessageActionsContext();
</script>

<div class="relative {justify === 'start' ? 'mt-2' : ''} flex h-6 items-center justify-between">
	<div
		class="{actionsPosition === 'left'
			? 'left-0'
			: 'right-0'} flex items-center gap-2 opacity-100 transition-opacity"
	>
		<div
			class="pointer-events-auto inset-0 flex items-center gap-1.5 opacity-100 transition-all duration-150"
		>
			<ActionIcon {...ACTION_ICON_PROPS} icon={Copy} onclick={messageActions.copy} tooltip="Copy" />

			{#if onRegenerate}
				<ActionIcon
					{...ACTION_ICON_PROPS}
					icon={RefreshCw}
					onclick={() => onRegenerate()}
					tooltip="Regenerate"
				/>
			{/if}
		</div>
	</div>
</div>
