<script lang="ts">
	// ZInC: the machine and the engine, from GET /zinc/stats, polled only while shown.
	import { settingsStore } from '#lib/stores/index.ts';
	import { getAuthHeaders } from '#lib/utils/api-headers.ts';
	import { onDestroy, onMount } from 'svelte';
	import type { ZincStats } from './zinc-stats';
	import { bytes, pct, rate } from './zinc-stats';

	const POLL_MS = 1500;
	const STATS_URL = './zinc/stats';

	let stats = $state<ZincStats | null>(null);
	let error = $state<string | null>(null);
	let timer: ReturnType<typeof setTimeout> | null = null;
	let stopped = false;

	async function poll() {
		try {
			const res = await fetch(STATS_URL, { headers: getAuthHeaders() });
			if (!res.ok) throw new Error(`HTTP ${res.status}`);
			stats = (await res.json()) as ZincStats;
			error = null;
		} catch (e) {
			error = e instanceof Error ? e.message : String(e);
		}
		if (!stopped) timer = setTimeout(poll, POLL_MS);
	}

	onMount(() => void poll());
	onDestroy(() => {
		stopped = true;
		if (timer) clearTimeout(timer);
	});

	// the window this browser asks for (model settings), else the server's
	let limit = $derived.by(() => {
		const server = stats?.engine.context.limit ?? 0;
		const own = Number(settingsStore.config.zincMaxContext);
		return own > 0 && (!server || own < server) ? own : server;
	});

	const EXPERTS: Record<string, string> = {
		locked: 'locked in RAM',
		mapped: 'file-mapped',
		none: 'none',
		ram: 'RAM copy'
	};
</script>

{#snippet bar(value: number | null | undefined)}
	<div class="h-1 w-full overflow-hidden rounded-full bg-muted-foreground/15">
		<div
			class="h-full rounded-full bg-foreground/60 transition-[width] duration-500"
			style:width="{Math.round(Math.min(1, Math.max(0, value ?? 0)) * 100)}%"
		></div>
	</div>
{/snippet}

{#snippet row(name: string, value: string, fraction?: number | null)}
	<div class="flex items-baseline justify-between gap-3">
		<span class="text-muted-foreground">{name}</span>
		<span class="tabular-nums">{value}</span>
	</div>
	{#if fraction !== undefined}
		{@render bar(fraction)}
	{/if}
{/snippet}

<div
	class="w-72 space-y-1.5 rounded-lg border border-border bg-background/95 p-3 text-caption shadow-lg backdrop-blur"
	data-slot="zinc-stats-panel"
>
	{#if !stats}
		<div class="text-muted-foreground">{error ? `Stats unavailable: ${error}` : 'Loading…'}</div>
	{:else}
		{@const m = stats.memory}
		{@const g = stats.gpu}
		{@const e = stats.engine}
		<div class="font-medium">Machine</div>
		{@render row(
			`CPU (${stats.cpu.cores} cores)`,
			pct(stats.cpu.utilization),
			stats.cpu.utilization
		)}
		{#if stats.cpu.per_core?.length}
			<div class="flex h-4 items-end gap-px" title="Per core">
				{#each stats.cpu.per_core as c, i (i)}
					<div class="flex-1 bg-foreground/50" style:height="{Math.max(4, c * 100)}%"></div>
				{/each}
			</div>
		{/if}
		{@render row('RAM', `${bytes(m.used)} / ${bytes(m.total)}`, m.total ? m.used / m.total : 0)}
		{@render row('ZInC RSS', bytes(m.process_rss))}
		{#if m.swap_total}
			{@render row(
				'Swap',
				`${bytes(m.swap_used)} / ${bytes(m.swap_total)}`,
				m.swap_used / m.swap_total
			)}
		{/if}
		{#if g}
			{@render row('GPU', pct(g.utilization), g.utilization)}
			{#if g.vram_total}
				{@render row(
					'VRAM',
					`${bytes(g.vram_used)} / ${bytes(g.vram_total)}`,
					(g.vram_used ?? 0) / g.vram_total
				)}
			{/if}
			{#if g.temperature_c !== undefined || g.power_w !== undefined}
				{@render row(
					'GPU temp / power',
					`${g.temperature_c ?? '–'} °C / ${g.power_w?.toFixed(0) ?? '–'}${g.power_limit_w ? ` of ${g.power_limit_w.toFixed(0)}` : ''} W`
				)}
			{/if}
		{/if}

		<div class="pt-1 font-medium">Engine {e.generating ? '· generating' : ''}</div>
		{@render row('Prefill', rate(e.last?.prefill_tok_s))}
		{@render row('Decode', rate(e.last?.decode_tok_s))}
		{@render row(
			'Context',
			`${e.context.used.toLocaleString()} / ${limit.toLocaleString()}`,
			limit ? e.context.used / limit : 0
		)}
		{#if e.experts}
			{@render row('Experts', EXPERTS[e.experts] ?? e.experts)}
		{/if}
		{#if e.expert_cache}
			{@render row(
				'Expert cache hits',
				`${pct(e.expert_cache.hit_rate)} of ${e.expert_cache.lookups.toLocaleString()}`
			)}
		{/if}
	{/if}
</div>
