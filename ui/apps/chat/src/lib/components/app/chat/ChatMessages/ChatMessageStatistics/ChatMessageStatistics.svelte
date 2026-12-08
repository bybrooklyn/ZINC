<script lang="ts">
	import { Clock, Gauge, WholeWord } from '@lucide/svelte';
	import { ChatMessageStatisticsBadge } from '#lib/components/app/index.ts';
	import { DEFAULT_PERFORMANCE_TIME, MS_PER_SECOND, STATS_UNITS } from '#lib/constants/index.ts';
	import { ChatMessageStatisticsMode } from '#lib/enums/index.ts';
	import { formatPerformanceTime } from '#lib/utils/index.ts';

	interface Props {
		predictedTokens?: number;
		predictedMs?: number;
		promptTokens?: number;
		promptMs?: number;
		mode?: ChatMessageStatisticsMode;
	}

	let {
		mode = ChatMessageStatisticsMode.GENERATION,
		predictedMs,
		predictedTokens,
		promptMs,
		promptTokens
	}: Props = $props();

	let hasGenerationStats = $derived(
		predictedTokens !== undefined &&
			predictedTokens > 0 &&
			predictedMs !== undefined &&
			predictedMs > 0
	);

	let tokensPerSecond = $derived(
		hasGenerationStats ? (predictedTokens! / predictedMs!) * MS_PER_SECOND : 0
	);
	let formattedTime = $derived(
		predictedMs !== undefined ? formatPerformanceTime(predictedMs) : DEFAULT_PERFORMANCE_TIME
	);

	let promptTokensPerSecond = $derived(
		promptTokens !== undefined && promptMs !== undefined && promptMs > 0
			? (promptTokens / promptMs) * MS_PER_SECOND
			: undefined
	);

	let formattedPromptTime = $derived(
		promptMs !== undefined ? formatPerformanceTime(promptMs) : undefined
	);

	let hasPromptStats = $derived(
		promptTokens !== undefined &&
			promptMs !== undefined &&
			promptTokensPerSecond !== undefined &&
			formattedPromptTime !== undefined
	);

	const fixedFormatter = new Intl.NumberFormat(undefined, {
		maximumFractionDigits: 2,
		minimumFractionDigits: 2
	});
</script>

<div class="inline-flex items-center gap-1 text-caption text-muted-foreground">
	<div class="flex items-center gap-1 max-md:pt-1">
		{#if mode === ChatMessageStatisticsMode.GENERATION && hasGenerationStats}
			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={WholeWord}
				tooltipLabel="Decoded tokens"
				value="{predictedTokens?.toLocaleString()} tokens"
			/>

			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={Clock}
				tooltipLabel="Decode time"
				value={formattedTime}
			/>

			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={Gauge}
				tooltipLabel="Decode speed"
				value="{fixedFormatter.format(tokensPerSecond)} {STATS_UNITS.TOKENS_PER_SECOND}"
			/>
		{:else if mode === ChatMessageStatisticsMode.READING && hasPromptStats}
			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={WholeWord}
				tooltipLabel="Prefill tokens"
				value="{promptTokens?.toLocaleString()} tokens"
			/>

			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={Clock}
				tooltipLabel="Prefill time"
				value={formattedPromptTime ?? '0s'}
			/>

			<ChatMessageStatisticsBadge
				class="bg-transparent"
				icon={Gauge}
				tooltipLabel="Prefill speed"
				value="{fixedFormatter.format(promptTokensPerSecond!)} {STATS_UNITS.TOKENS_PER_SECOND}"
			/>
		{/if}
	</div>
</div>
