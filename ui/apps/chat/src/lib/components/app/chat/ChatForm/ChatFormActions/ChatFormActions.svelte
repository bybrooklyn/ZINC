<script lang="ts">
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { Square } from '@lucide/svelte';
	import {
		ChatFormActionsAdd,
		ChatFormActionSubmit,
		ZincContextGauge,
		ZincThinkingLevel,
		ZincToolsMode
	} from '#lib/components/app/index.ts';
	import { CHAT_FORM_CONTROLS_FADE_MS, CHAT_FORM_CONTROLS_GROW_MS } from '#lib/constants/index.ts';
	import { setChatFormActionsContext } from '#lib/contexts/index.ts';
	import { conversationsStore, deviceStore } from '#lib/stores/index.ts';
	import { cubicInOut } from 'svelte/easing';
	import { fade } from 'svelte/transition';

	interface Props {
		canSend?: boolean;
		class?: string;
		disabled?: boolean;
		/** Lay the actions out in the row around them, the add button first, the rest last. */
		inline?: boolean;
		isLoading?: boolean;
		showAddButton?: boolean;
		onFileUpload?: () => void;
		onFolderUpload?: () => void;
		onFilesSelect?: (files: File[]) => void;
		onStop?: () => void;
	}

	let {
		canSend = false,
		class: className = '',
		disabled = false,
		inline = false,
		isLoading = false,
		onFilesSelect,
		onFileUpload,
		onFolderUpload,
		onStop,
		showAddButton = true
	}: Props = $props();

	let showStop = $derived(isLoading && !canSend);

	setChatFormActionsContext({
		get disabled() {
			return disabled;
		},
		get onFilesSelect() {
			return onFilesSelect;
		},
		get onFileUpload() {
			return onFileUpload;
		},
		get onFolderUpload() {
			return onFolderUpload;
		}
	});
</script>

<div
	style:container-type={inline ? undefined : 'inline-size'}
	class={[
		inline ? 'contents' : 'flex w-full items-center gap-3',
		className,
		!showAddButton && 'justify-end'
	]}
>
	{#if showAddButton}
		<div class={['flex items-center gap-2', inline ? 'order-first' : 'mr-auto']}>
			<ChatFormActionsAdd />
		</div>
	{/if}

	<!-- ZInC: the tools and the thinking level where the model was; the context dial as upstream's -->
	<div
		in:fade={{
			delay: CHAT_FORM_CONTROLS_FADE_MS + CHAT_FORM_CONTROLS_GROW_MS,
			duration: CHAT_FORM_CONTROLS_FADE_MS,
			easing: cubicInOut
		}}
		out:fade={{ duration: CHAT_FORM_CONTROLS_FADE_MS, easing: cubicInOut }}
		class="flex items-center gap-0.5 md:mr-2 md:gap-1.5"
	>
		{#if conversationsStore.mode === 'full'}
			<ZincToolsMode {disabled} />
		{/if}
		<ZincThinkingLevel {disabled} />
		{#if !deviceStore.isMobile}
			<ZincContextGauge />
		{/if}
	</div>

	{#if showStop}
		<Button
			class="group size-8 rounded-full p-0 max-md:size-9 hover:bg-destructive/10!"
			onclick={onStop}
			type="button"
			variant="secondary"
		>
			<span class="sr-only">Stop</span>

			<Square
				class="size-icon-md fill-muted-foreground stroke-muted-foreground group-hover:fill-destructive group-hover:stroke-destructive hover:fill-destructive hover:stroke-destructive"
			/>
		</Button>
	{:else}
		<ChatFormActionSubmit {canSend} {disabled} />
	{/if}
</div>
