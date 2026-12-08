<script lang="ts">
	import {
		ChatMessageActionIcons,
		ChatMessageStatistics,
		ChatMessageUserBubble
	} from '#lib/components/app/chat/index.ts';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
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
	// the latest exchange keeps its stats in view; earlier messages show them on hover
	let hidesStatsUntilHover = $derived(
		!isLastUserMessage && !currentConfig[SETTINGS_KEYS.ALWAYS_SHOW_MESSAGE_STATS]
	);
</script>

<div
	aria-label="User message with actions"
	class="chat-message-user group flex flex-col items-end gap-2 {className}"
	role="group"
>
	<ChatMessageUserBubble attachments={message.extra} content={message.content} renderMarkdown />

	{#if currentConfig.showMessageStats && readingStats}
		<div
			class={[
				'info grid w-full justify-items-end gap-4 tabular-nums',
				hidesStatsUntilHover && 'message-meta'
			]}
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
