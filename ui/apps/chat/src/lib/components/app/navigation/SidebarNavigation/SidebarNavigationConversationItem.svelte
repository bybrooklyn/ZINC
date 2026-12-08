<script lang="ts">
	import * as Tooltip from '#lib/llama-ui/components/ui/tooltip/index.ts';
	import { Loader2, MoreHorizontal, Square } from '@lucide/svelte';
	import {
		ContextMenuActions,
		ConversationActions,
		DropdownMenuActions,
		TruncatedText
	} from '#lib/components/app/index.ts';
	import { ICON_CLASS_DEFAULT, ROW_LONG_PRESS_MS, UI_DATA_ATTRS } from '#lib/constants/index.ts';
	import { useLongPress } from '#lib/hooks/use-long-press.svelte.ts';
	import { chatStore, deviceStore, uiStore } from '#lib/stores/index.ts';
	import type { DatabaseConversation, MenuAction } from '#lib/types/index.ts';
	import { hapticTap } from '#lib/utils/index.ts';
	import { onMount, tick } from 'svelte';

	interface Props {
		isActive?: boolean;
		conversation: DatabaseConversation;
		onSelect?: (id: string) => void;
		onStop?: (id: string) => void;
	}

	let { conversation, isActive = false, onSelect, onStop }: Props = $props();

	let renderActionsDropdown = $state(false);
	let dropdownOpen = $state(false);
	let contextMenuOpen = $state(false);
	let rowElement = $state<HTMLButtonElement | null>(null);

	// a phone has no three-dot trigger: holding the row opens its menu, anchored to the row
	const longPress = useLongPress({
		enabled: () => deviceStore.isMobile,
		onLongPress: openHoldMenu
	});

	// the hold itself taps the haptic engine
	async function openHoldMenu() {
		renderActionsDropdown = true;
		await tick();
		dropdownOpen = true;
	}

	let isLoading = $derived(chatStore.getAllLoadingChats().includes(conversation.id));

	function handleStop(event: Event) {
		event.stopPropagation();
		onStop?.(conversation.id);
	}

	function handleGlobalEditEvent(event: Event) {
		const customEvent = event as CustomEvent<{ conversationId: string }>;
		if (customEvent.detail.conversationId === conversation.id && isActive) {
			uiStore.openConversationRename(conversation.id);
		}
	}

	function handleMouseLeave() {
		if (!dropdownOpen) {
			renderActionsDropdown = false;
		}
	}

	function handleMouseOver() {
		renderActionsDropdown = true;
	}

	function handleSelect() {
		if (deviceStore.isMobile) hapticTap();
		onSelect?.(conversation.id);
	}

	$effect(() => {
		if (!dropdownOpen) {
			renderActionsDropdown = false;
		}
	});

	onMount(() => {
		document.addEventListener('edit-active-conversation', handleGlobalEditEvent as EventListener);
		return () => {
			document.removeEventListener(
				'edit-active-conversation',
				handleGlobalEditEvent as EventListener
			);
		};
	});
</script>

<ConversationActions {conversation} {isActive}>
	{#snippet children(actions)}
		{@render row(actions)}
	{/snippet}
</ConversationActions>

{#snippet row(actions: MenuAction[])}
	<ContextMenuActions bind:open={contextMenuOpen} {actions} >
		<button
			bind:this={rowElement}
			style:--row-hold-ms="{ROW_LONG_PRESS_MS}ms"
			class={[
				'group flex min-h-9 w-full cursor-pointer items-center justify-between space-x-3 rounded-lg px-2 py-1.5 text-left select-none [-webkit-touch-callout:none] transition-[background-color,color,scale] hover:bg-foreground/10 hover:text-foreground max-md:min-h-12 max-md:rounded-2xl max-md:px-3.5 max-md:py-3 md:min-h-8 md:py-1',
				isActive ? 'selected-row-surface text-accent-foreground' : 'text-foreground/75',
				contextMenuOpen && 'bg-foreground/10',
				// the row sinks while a finger holds it, and stays lit while its menu is open
				longPress.isPressing && 'scale-97 bg-foreground/10 duration-(--row-hold-ms) ease-out',
				deviceStore.isMobile && dropdownOpen && 'bg-foreground/10'
			]}
			{...{ [UI_DATA_ATTRS.CONVERSATION_ROW]: conversation.id }}
			onclick={handleSelect}
			onclickcapture={longPress.handleClickCapture}
			oncontextmenu={longPress.handleContextMenu}
			ondragstart={(e) => e.preventDefault()}
			onfocusin={handleMouseOver}
			onfocusout={(e) => {
				if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
					handleMouseLeave();
				}
			}}
			onmouseleave={handleMouseLeave}
			onmouseover={handleMouseOver}
			onpointercancel={longPress.handlePointerEnd}
			onpointerdown={longPress.handlePointerDown}
			onpointermove={longPress.handlePointerMove}
			onpointerup={longPress.handlePointerEnd}
		>
			<div class="flex min-w-0 flex-1 items-center gap-2">
				{#if isLoading}
					<Tooltip.Root>
						<Tooltip.Trigger>
							<div
								aria-label="Stop generation"
								class="stop-button flex {ICON_CLASS_DEFAULT} shrink-0 cursor-pointer items-center justify-center rounded text-muted-foreground transition-colors hover:text-foreground"
								onclick={handleStop}
								onkeydown={(e) => e.key === 'Enter' && handleStop(e)}
								role="button"
								tabindex="0"
							>
								<Loader2 class="loading-icon h-3.5 w-3.5 animate-spin" />

								<Square class="stop-icon hidden h-3 w-3 fill-current text-destructive" />
							</div>
						</Tooltip.Trigger>

						<Tooltip.Content>
							<p>Stop generation</p>
						</Tooltip.Content>
					</Tooltip.Root>
				{/if}

				<TruncatedText
					class="text-body-sm max-md:text-body"
					showTooltip={false}
					text={conversation.name}
				/>
			</div>

			{#if renderActionsDropdown && actions.length}
				<!-- a phone opens the menu by holding the row, so it shows no trigger -->
				<div class="actions flex items-center" hidden={deviceStore.isMobile}>
					<DropdownMenuActions
						bind:open={dropdownOpen}
						{actions}
						anchor={deviceStore.isMobile ? rowElement : null}
						triggerIcon={MoreHorizontal}
						triggerTooltip="More actions"
					/>
				</div>
			{/if}
		</button>
	</ContextMenuActions>
{/snippet}

<style>
	button {
		.stop-button {
			:global(.stop-icon) {
				display: none;
			}

			:global(.loading-icon) {
				display: block;
			}
		}
	}

	/* the row's menu waits for a hover where there is one; a touch screen shows it all along */
	@media (hover: hover) and (pointer: fine) {
		button :global([data-slot='dropdown-menu-trigger']:not([data-state='open'])) {
			opacity: 0;
		}

		button:is(:hover, :focus-within) :global([data-slot='dropdown-menu-trigger']) {
			opacity: 1;
		}

		button:hover {
			.stop-button {
				:global(.stop-icon) {
					display: block;
				}

				:global(.loading-icon) {
					display: none;
				}
			}
		}
	}
</style>
