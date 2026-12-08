<script lang="ts">
	// ZInC: a rich answer's bar or line chart, drawn from validated numbers (rich-chart.ts).
	import type { RichBlock } from './rich-blocks.ts';
	import { layout, VIEW } from './rich-chart.ts';

	let { block }: { block: Extract<RichBlock, { type: 'chart' }> } = $props();

	// drawn at its own width, so the text keeps its size on a phone
	let width = $state(600);
	const g = $derived(layout(block, width));
	const named = $derived(block.series.some((s) => s.name));
</script>

<figure bind:clientWidth={width} class="rich-chart">
	<svg aria-label={block.title || 'Chart'} role="img" viewBox="0 0 {g.w} {VIEW.h}">
		{#each g.yTicks as t (t.y)}
			<line class="grid" x1={VIEW.left} x2={g.w - VIEW.right} y1={t.y} y2={t.y} />
			<text class="tick" dominant-baseline="middle" text-anchor="end" x={VIEW.left - 6} y={t.y}>{t.text}</text>
		{/each}
		{#if block.kind === 'bar'}
			{#each g.bars as b, i (i)}
				<rect class="s{b.series}" height={b.h} rx="2" width={b.w} x={b.x} y={b.y} />
			{/each}
		{:else}
			{#each g.lines as l (l.series)}
				<polyline class="s{l.series}" fill="none" points={l.points} stroke-linejoin="round" stroke-width="2" />
			{/each}
		{/if}
		<line class="axis" x1={VIEW.left} x2={g.w - VIEW.right} y1={g.zero} y2={g.zero} />
		{#each g.xLabels as l, i (i)}
			<text class="tick" text-anchor="middle" x={l.x} y={VIEW.h - 8}>{l.text}</text>
		{/each}
	</svg>

	{#if named}
		<figcaption>
			{#each block.series as s, i (i)}
				<span><i class="s{i}"></i>{s.name}</span>
			{/each}
		</figcaption>
	{/if}
</figure>

<style>
	.rich-chart {
		margin: 0;
	}
	svg {
		display: block;
		width: 100%;
		height: auto;
		overflow: visible;
	}
	.grid {
		stroke: color-mix(in oklch, var(--line-default) 40%, transparent);
	}
	.axis {
		stroke: var(--line-default);
	}
	.tick {
		fill: var(--fg-muted);
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	figcaption {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1rem;
		margin-top: 0.5rem;
		font-size: 0.8125rem;
		color: var(--fg-muted);
	}
	figcaption span {
		display: inline-flex;
		align-items: center;
		gap: 0.375rem;
	}
	figcaption i {
		width: 0.625rem;
		height: 0.625rem;
		border-radius: 2px;
	}
	/* six series, six hues from the theme */
	.s0 {
		--c: var(--fg-info);
	}
	.s1 {
		--c: var(--fg-success);
	}
	.s2 {
		--c: var(--fg-warning);
	}
	.s3 {
		--c: var(--fg-danger);
	}
	.s4 {
		--c: var(--fg-soft);
	}
	.s5 {
		--c: var(--fg-default);
	}
	rect,
	figcaption i {
		fill: var(--c);
		background: var(--c);
	}
	polyline {
		stroke: var(--c);
	}
</style>
