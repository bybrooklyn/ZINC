<script lang="ts">
	// ZInC: a plain textarea, as upstream's input was before its markdown editor; it reads
	// the same for plain text.
	import { deviceStore } from '#lib/stores/index.ts';
	import { onMount } from 'svelte';
	import type { ClassValue } from 'svelte/elements';

	interface Props {
		class?: ClassValue;
		/** One line tall, beside the actions instead of above them. */
		compact?: boolean;
		/** The height of the text, which the form reads to know when it fills a line. */
		contentHeight?: number | null;
		disabled?: boolean;
		/** Fill the expanded chat form: the editor takes all its height and scrolls inside. */
		expanded?: boolean;
		onInput?: () => void;
		onKeydown?: (event: KeyboardEvent) => void;
		onPaste?: (event: ClipboardEvent) => void;
		placeholder?: string;
		value?: string;
	}

	let {
		class: className = '',
		compact = false,
		contentHeight = $bindable(null),
		disabled = false,
		expanded = false,
		onInput,
		onKeydown,
		onPaste,
		placeholder = 'Ask anything...',
		value = $bindable('')
	}: Props = $props();

	let area: HTMLTextAreaElement | undefined = $state();
	let box: HTMLDivElement | undefined = $state();

	// the text's height: the textarea grows with it, and the form picks its rows by it
	$effect(() => {
		void value;
		if (!area) return;
		area.style.height = 'auto';
		area.style.height = `${area.scrollHeight}px`;
		contentHeight = area.scrollHeight;
	});

	onMount(() => {
		if (!deviceStore.isMobile) area?.focus();
	});

	export function focus() {
		if (!deviceStore.isMobile) area?.focus();
	}

	/** The element that sets the editor's height. */
	export function getBox() {
		return box;
	}

	export function getContentDOM() {
		return area;
	}
</script>

<div
	bind:this={box}
	class={[
		'chat-form-input',
		compact ? 'compact' : 'mb-0.5',
		expanded && 'expanded',
		disabled && 'cursor-not-allowed',
		className
	]}
>
	<textarea
		bind:this={area}
		bind:value
		class="block w-full resize-none border-0 bg-transparent p-0 text-base leading-6 outline-none placeholder:text-muted-foreground focus:ring-0"
		{disabled}
		oninput={onInput}
		onkeydown={onKeydown}
		onpaste={onPaste}
		{placeholder}
		rows="1"
	></textarea>
</div>

<style>
	.chat-form-input {
		display: flex;
		flex: 1 1 auto;
		flex-direction: column;
		box-sizing: content-box;
		min-height: 2.25rem;
		max-height: var(--max-message-height);
		line-height: 1.5rem;
		overflow-y: auto;
	}

	.chat-form-input.expanded {
		max-height: none;
	}

	.chat-form-input.compact {
		min-height: 1.5rem;
	}
</style>
