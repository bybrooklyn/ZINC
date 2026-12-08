<script lang="ts">
	import {
		ChatMessageActionIcons,
		ChatMessageAssistantResponse,
		ChatMessageStatistics
	} from '#lib/components/app/index.ts';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { ChatMessageStatisticsMode } from '#lib/enums/index.ts';
	import { chatStore, settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		class?: string;
		isLastAssistantMessage?: boolean;
		message: DatabaseMessage;
		onRegenerate: () => void;
	}

	let { class: className = '', isLastAssistantMessage = false, message, onRegenerate }: Props =
		$props();

	let currentConfig = $derived(settingsStore.config);
	let isLive = $derived(isLastAssistantMessage && chatStore.isLoading);
	let timings = $derived(message.timings);

	// the latest exchange keeps its stats and actions in view; earlier messages
	// show them on hover, and the setting can keep their stats in view as well
	let hidesStatsUntilHover = $derived(
		!isLastAssistantMessage && !currentConfig[SETTINGS_KEYS.ALWAYS_SHOW_MESSAGE_STATS]
	);

	let assistantEl: HTMLDivElement | undefined = $state();
	let lastUserMessageHeight = $state(0);
	let assistantMarginTop = $state(0);

	// The measured CSS vars feed the :last-child min-height rule only, so only
	// the last assistant message needs them. Reading isLastAssistantMessage
	// here also re-runs the effect when this message stops being the last.
	$effect(() => {
		if (!assistantEl || !isLastAssistantMessage) return;

		assistantMarginTop = Math.round(parseFloat(getComputedStyle(assistantEl).marginTop));

		const chatMessageEl = assistantEl.closest('.chat-message');
		const previousChatMessage = chatMessageEl?.previousElementSibling;
		const userMessageEl = previousChatMessage?.querySelector(
			'.chat-message-user'
		) as HTMLElement | null;

		if (!previousChatMessage || !userMessageEl) {
			lastUserMessageHeight = 0;

			return;
		}

		// a first exchange opened only by synthetic rows (e.g. the working
		// directory notice) must fit the screen as well, so they count as part
		// of the user turn; real earlier messages still scroll away above it
		const leadingRows: Element[] = [];

		for (
			let row = previousChatMessage.previousElementSibling;
			row;
			row = row.previousElementSibling
		) {
			leadingRows.unshift(row);
		}

		const leadingRowsAreSynthetic =
			leadingRows.length > 0 &&
			leadingRows.every((row) => row.classList.contains('chat-message--synthetic'));
		const updateHeight = () => {
			const rect = userMessageEl.getBoundingClientRect();
			const marginTop = Math.round(parseFloat(getComputedStyle(userMessageEl).marginTop));
			const leadingHeight = leadingRowsAreSynthetic
				? previousChatMessage.getBoundingClientRect().top -
					leadingRows[0].getBoundingClientRect().top
				: 0;

			lastUserMessageHeight = Math.round(rect.height + marginTop + leadingHeight);
		};

		updateHeight();

		const resizeObserver = new ResizeObserver(updateHeight);

		resizeObserver.observe(userMessageEl);

		if (leadingRowsAreSynthetic) {
			for (const row of leadingRows) resizeObserver.observe(row);
		}

		return () => {
			resizeObserver.disconnect();
		};
	});

</script>

<div
	bind:this={assistantEl}
	style:--assistant-margin-top={assistantMarginTop > 0 ? `${assistantMarginTop}px` : undefined}
	style:--last-user-message-height={lastUserMessageHeight > 0
		? `${lastUserMessageHeight}px`
		: undefined}
	aria-label="Assistant message with actions"
	class="chat-message-assistant text-md group w-full leading-7.5 {className}"
	role="group"
>
	<ChatMessageAssistantResponse isStreaming={isLive} {message} />

	{#if currentConfig.showMessageStats && timings?.predicted_n && timings.predicted_ms}
		<div class={['info my-4 grid gap-4 tabular-nums', hidesStatsUntilHover && 'message-meta']}>
			<div class="inline-flex flex-wrap items-start gap-2 text-caption text-muted-foreground">
				<ChatMessageStatistics
					mode={ChatMessageStatisticsMode.GENERATION}
					predictedMs={timings.predicted_ms}
					predictedTokens={timings.predicted_n}
					promptMs={timings.prompt_ms}
					promptTokens={timings.prompt_n}
				/>
			</div>
		</div>
	{/if}

	{#if !isLive && (message.content || message.timings)}
		<div class={isLastAssistantMessage ? undefined : 'message-meta'}>
			<ChatMessageActionIcons
				actionsPosition="left"
				justify="start"
				onRegenerate={isLastAssistantMessage ? onRegenerate : undefined}
			/>
		</div>
	{/if}
</div>

<style>
	/* The reply's minimum height decides where a sent message rests once it
	   glides up, and the top offset adds room above it. A phone's floating
	   header covers the top of the page, so there it rests below the header. */
	:global(.chat-message):last-child .chat-message-assistant {
		--sent-message-top-offset: var(--page-top);
		--assistant-min-height-offset: calc(
			var(--last-user-message-height, 19rem) + var(--chat-form-height, 6rem) +
				var(--chat-form-bottom-position, 0.5rem) + var(--chat-form-padding-top, 6rem) +
				var(--assistant-margin-top, 1rem) + var(--chat-tabs-offset, 0px) +
				var(--sent-message-top-offset)
		);
		min-height: calc(100dvh - var(--assistant-min-height-offset));

		@media (width > 768px) {
			--sent-message-top-offset: 0.5rem;
			--assistant-min-height-offset: calc(
				var(--last-user-message-height, 18rem) + var(--chat-form-height, 6rem) +
					var(--chat-form-bottom-position, 1rem) + var(--chat-form-padding-top, 6rem) +
					var(--assistant-margin-top, 1rem) + var(--chat-tabs-offset, 0px) +
					var(--sent-message-top-offset)
			);
		}
	}
</style>
