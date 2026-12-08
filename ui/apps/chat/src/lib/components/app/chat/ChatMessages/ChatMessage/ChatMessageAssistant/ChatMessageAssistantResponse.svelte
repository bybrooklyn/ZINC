<script lang="ts">
	// A reply: the model's reasoning, ZInC's tool steps (one line each, with the approval card in
	// manual mode), the answer, and the numbered sources under it.
	import ChatMessageReasoningBlock from '../../ChatMessageReasoningBlock.svelte';
	import ChatMessageAssistantProcessingInfo from './ChatMessageAssistantProcessingInfo.svelte';
	import { ChatMessageSources, ChatMessageToolSteps, MarkdownContent } from '#lib/components/app/index.ts';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		message: DatabaseMessage;
		/** this is the reply streaming now */
		isStreaming?: boolean;
	}

	let { isStreaming = false, message }: Props = $props();

	let reasoningOpen = $state<boolean | undefined>(undefined);
	const showWorkInProgress = $derived(
		Boolean(settingsStore.config[SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS])
	);
	const reasoning = $derived(message.reasoningContent ?? '');
	const thinking = $derived(isStreaming && !!reasoning && !message.content);
	const sources = $derived((message.tools ?? []).flatMap((t) => t.sources ?? []));
	const waiting = $derived((message.tools ?? []).some((t) => t.waiting || t.ok === undefined));
	const showStatus = $derived(isStreaming && !message.content && !reasoning && !waiting);
</script>

<div class="assistant-response">
	{#if reasoning}
		<ChatMessageReasoningBlock
			attachments={message.extra}
			isStreaming={thinking}
			onToggle={() => (reasoningOpen = !(reasoningOpen ?? showWorkInProgress))}
			open={reasoningOpen ?? showWorkInProgress}
			section={{ content: reasoning, pending: thinking }}
		/>
	{/if}

	{#if message.tools?.length}
		<ChatMessageToolSteps steps={message.tools} />
	{/if}

	{#if message.content}
		<div class="assistant-response-text">
			<MarkdownContent attachments={message.extra} content={message.content} />
		</div>
	{/if}

	{#if sources.length && !isStreaming}
		<ChatMessageSources {sources} />
	{/if}

	{#if showStatus}
		<ChatMessageAssistantProcessingInfo text="Processing…" />
	{/if}
</div>

<style>
	.assistant-response {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		width: 100%;
		max-width: 48rem;
	}

	.assistant-response > :global(*) {
		min-width: 0;
	}

	/* the answer stands a little apart from the reasoning above it, as in a trace */
	.assistant-response > :global(:not(.assistant-response-text) + .assistant-response-text) {
		margin-top: 0.25rem;
	}
</style>
