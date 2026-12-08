<script lang="ts">
	// ZInC: upstream's context dial (ContextGaugeDial), fed by the last reply's timings and /props
	import * as Tooltip from '#lib/llama-ui/components/ui/tooltip/index.ts';
	import GlassKey from '#lib/components/app/actions/GlassKey.svelte';
	import { conversationsStore, serverStore } from '#lib/stores/index.ts';

	// corner: a phone's glass key at the top right, as upstream's
	let { class: className = '', corner = false }: { class?: string; corner?: boolean } = $props();

	const R = 11;
	const C = 2 * Math.PI * R;

	let used = $derived.by(() => {
		const t = conversationsStore.activeMessages.findLast((m) => m.timings)?.timings;
		return t ? (t.cache_n ?? 0) + (t.prompt_n ?? 0) + (t.predicted_n ?? 0) : 0;
	});
	let limit = $derived(serverStore.nCtx);
	let percent = $derived(limit ? Math.min(100, (used / limit) * 100) : null);
	let level = $derived(
		!percent
			? 'text-muted-foreground'
			: percent >= 90
				? 'text-fg-danger'
				: percent >= 70
					? 'text-fg-warning'
					: 'text-fg-info'
	);
	let text = $derived(
		`Context: ${used.toLocaleString()}${limit ? ` / ${limit.toLocaleString()}` : ''} tokens` +
			(percent !== null ? ` (${Math.round(percent)}%)` : '')
	);
</script>

{#snippet dial()}
	<svg class={corner ? 'size-6' : 'size-5'} fill="none" viewBox="0 0 32 32">
		<circle cx="16" cy="16" r={R} stroke="currentColor" stroke-opacity="0.1" stroke-width="3" />
		<circle
			class="transition-colors duration-300 {level}"
			cx="16"
			cy="16"
			r={R}
			stroke="currentColor"
			stroke-dasharray={C}
			stroke-dashoffset={C * (1 - (percent ?? 0) / 100)}
			stroke-linecap="round"
			stroke-width="3"
			transform="rotate(-90 16 16)"
		/>
	</svg>
{/snippet}

{#if corner}
	<GlassKey class={className} label="Context usage" title={text}>{@render dial()}</GlassKey>
{:else}
	<Tooltip.Root>
		<Tooltip.Trigger
			aria-label="Context usage"
			class="flex size-7 items-center justify-center rounded-full hover:bg-accent"
		>
			{@render dial()}
		</Tooltip.Trigger>
		<Tooltip.Content>
			<p>{text}</p>
		</Tooltip.Content>
	</Tooltip.Root>
{/if}
