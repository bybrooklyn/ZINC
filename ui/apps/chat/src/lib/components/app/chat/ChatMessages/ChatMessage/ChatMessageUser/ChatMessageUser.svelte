<script lang="ts">
	import {
		ChatMessageActionIcons,
		ChatMessageStatistics,
		ChatMessageUserBubble
	} from '#lib/components/app/chat/index.ts';
	import { ChatMessageStatisticsMode } from '#lib/enums/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		class?: string;
		message: DatabaseMessage;
		isLastUserMessage?: boolean;
		nextAssistantMessage?: DatabaseMessage | null;
	}

	let {
		class: className = '',
		isLastUserMessage = false,
		message,
		nextAssistantMessage = null
	}: Props = $props();

	const currentConfig = $derived(settingsStore.config);
	// reading stats come from the reply that followed this turn
	let readingStats = $derived.by(() => {
		const t = nextAssistantMessage?.timings;
		return t?.prompt_n && t?.prompt_ms ? { promptMs: t.prompt_ms, promptTokens: t.prompt_n } : null;
	});
	// ZInC: the reading stats show on hover, or on a tap where there is no hover (owner's call)
	let revealed = $state(false);
	const toggle = () => {
		if (matchMedia('(hover: none)').matches) revealed = !revealed;
	};
</script>

<div
	aria-label="User message with actions"
	class="chat-message-user group flex flex-col items-end gap-2 {className}"
	role="group"
>
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div class="contents" onclick={toggle}>
		<ChatMessageUserBubble attachments={message.extra} content={message.content} renderMarkdown />
	</div>

	{#if currentConfig.showMessageStats && readingStats}
		<div
			class="reading-stats info grid w-full justify-items-end gap-4 tabular-nums"
			data-revealed={revealed || undefined}
		>
			<div class="inline-flex flex-wrap items-start justify-end gap-2 text-caption text-muted-foreground">
				<ChatMessageStatistics
					mode={ChatMessageStatisticsMode.READING}
					promptMs={readingStats.promptMs}
					promptTokens={readingStats.promptTokens}
				/>
			</div>
		</div>
	{/if}

	<div class={['max-w-4/5', !isLastUserMessage && 'message-meta']}>
		<ChatMessageActionIcons actionsPosition="right" justify="end" />
	</div>
</div>
