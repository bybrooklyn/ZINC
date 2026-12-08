<script lang="ts">
	// ZInC: a rich answer's bar or line chart from validated numbers (rich-chart.ts). Hover or
	// tap a label's slot for its values; a hidden table carries them for screen readers.
	import type { RichBlock } from './rich-blocks.ts';
	import { layout, VIEW } from './rich-chart.ts';

	let { block }: { block: Extract<RichBlock, { type: 'chart' }> } = $props();

	// drawn at its own width, so the text keeps its size on a phone
	let width = $state(600);
	let fig = $state<HTMLElement>();
	let active = $state<number | null>(null);
	const g = $derived(layout(block, width));
	const named = $derived(block.series.length > 1 && block.series.some((s) => s.name));
	const tip = $derived(active === null ? null : g.slots[active]);
	const unit = $derived(block.unit ? ` ${block.unit}` : '');

	function slotAt(e: PointerEvent): number | null {
		const r = (e.currentTarget as SVGElement).getBoundingClientRect();
		const i = g.slots.findIndex((s) => e.clientX - r.left >= s.x && e.clientX - r.left < s.x + s.w);
		return i < 0 ? null : i;
	}
</script>

<svelte:window onpointerdown={(e) => fig && !fig.contains(e.target as Node) && (active = null)} />

<figure bind:clientWidth={width} bind:this={fig} class="rich-chart">
	{#if named}
		<div class="legend">
			{#each block.series as s, i (i)}
				<span><i class="key s{i}" class:line={block.kind === 'line'}></i>{s.name}</span>
			{/each}
		</div>
	{/if}

	<svg
		aria-hidden="true"
		class:hovering={active !== null}
		onpointerdown={(e) => (active = slotAt(e))}
		onpointerleave={(e) => e.pointerType === 'mouse' && (active = null)}
		onpointermove={(e) => e.pointerType === 'mouse' && (active = slotAt(e))}
		viewBox="0 0 {g.w} {VIEW.h}"
	>
		{#if block.unit}
			<text class="tick" dominant-baseline="hanging" x="0" y="0">{block.unit}</text>
		{/if}
		{#each g.yTicks as t (t.y)}
			<line class="grid" x1={VIEW.left} x2={g.w - VIEW.right} y1={t.y} y2={t.y} />
			<text class="tick" dominant-baseline="middle" text-anchor="end" x={VIEW.left - 8} y={t.y}>{t.text}</text>
		{/each}
		{#if tip}
			<line class="cross" x1={tip.cx} x2={tip.cx} y1={VIEW.top} y2={g.zero} />
		{/if}
		{#if block.kind === 'bar'}
			{#each g.bars as b, i (i)}
				<path class="bar s{b.series}" class:dim={active !== null && active !== b.i} d={b.d} />
			{/each}
			{#if g.labelled}
				{#each g.bars as b, i (i)}
					<text class="value" text-anchor="middle" x={b.label.x} y={b.label.y}>{b.label.text}</text>
				{/each}
			{/if}
		{:else}
			{#each g.lines as l (l.series)}
				{#if l.area}<path class="area s{l.series}" d={l.area} />{/if}
				<path class="line s{l.series}" d={l.d} />
			{/each}
			{#if tip}
				{#each tip.points as p, si (si)}
					<circle class="dot s{si}" cx={p[0]} cy={p[1]} r="4" />
				{/each}
			{/if}
		{/if}
		<line class="axis" x1={VIEW.left} x2={g.w - VIEW.right} y1={g.zero} y2={g.zero} />
		{#each g.xLabels as l, i (i)}
			<text class="tick" text-anchor="middle" x={l.x} y={VIEW.h - 6}>{l.text}</text>
		{/each}
	</svg>

	{#if tip && active !== null}
		<div class="tip" style:left="{Math.min(Math.max(tip.cx, 70), g.w - 70)}px" style:top="{tip.top}px">
			<div class="tip-label">{block.labels[active]}</div>
			{#each block.series as s, si (si)}
				<div class="tip-row">
					<i class="key line s{si}"></i>
					<b>{s.values[active]}{unit}</b>
					{#if s.name}<span>{s.name}</span>{/if}
				</div>
			{/each}
		</div>
	{/if}

	<table class="sr-only">
		{#if block.title}<caption>{block.title}</caption>{/if}
		<thead>
			<tr>
				<th></th>
				{#each block.series as s, i (i)}<th>{s.name || 'Value'}{unit}</th>{/each}
			</tr>
		</thead>
		<tbody>
			{#each block.labels as l, i (i)}
				<tr>
					<th>{l}</th>
					{#each block.series as s, j (j)}<td>{s.values[i]}</td>{/each}
				</tr>
			{/each}
		</tbody>
	</table>
</figure>

<style>
	.rich-chart {
		position: relative;
		margin: 0;
		touch-action: pan-y;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 0.25rem 1rem;
		margin-bottom: 0.5rem;
		font-size: 0.8125rem;
		color: var(--fg-muted);
	}
	.legend span,
	.tip-row {
		display: inline-flex;
		align-items: center;
		gap: 0.375rem;
	}
	.key {
		width: 0.625rem;
		height: 0.625rem;
		border-radius: 2px;
		background: var(--c);
	}
	.key.line {
		height: 2px;
		border-radius: 1px;
	}
	svg {
		display: block;
		width: 100%;
		height: auto;
		overflow: visible;
	}
	.grid {
		stroke: color-mix(in oklch, var(--line-default) 45%, transparent);
	}
	.axis {
		stroke: var(--line-default);
	}
	.cross {
		stroke: var(--line-default);
		stroke-width: 1;
	}
	.tick,
	.value {
		fill: var(--fg-muted);
		font-size: 11px;
		font-variant-numeric: tabular-nums;
	}
	.value {
		fill: var(--fg-soft);
	}
	.bar {
		fill: var(--c);
		transition: opacity 120ms ease-out;
	}
	.bar.dim {
		opacity: 0.5;
	}
	.line {
		fill: none;
		stroke: var(--c);
		stroke-width: 2;
		stroke-linecap: round;
		stroke-linejoin: round;
	}
	.area {
		fill: var(--c);
		opacity: 0.1;
	}
	.dot {
		fill: var(--c);
		stroke: var(--surface-page);
		stroke-width: 2;
	}
	/* the app's own tooltip: a small dark pill */
	.tip {
		position: absolute;
		z-index: 10;
		transform: translate(-50%, calc(-100% - 8px));
		pointer-events: none;
		display: grid;
		gap: 0.125rem;
		padding: 0.375rem 0.75rem;
		border-radius: var(--radius-md, 0.375rem);
		background: var(--action-primary);
		color: var(--fg-on-action);
		box-shadow:
			inset 0 0 0 1px var(--highlight-inverse),
			var(--elevation-surface);
		font-size: 0.75rem;
		white-space: nowrap;
	}
	.tip-label {
		opacity: 0.7;
	}
	.tip-row b {
		font-weight: 600;
		font-variant-numeric: tabular-nums;
	}
	.tip-row span {
		opacity: 0.7;
	}
	/* muted series hues from the brand's sky and cinder (llama-brand colors.css) and four more,
	   one set for each theme, each checked as a palette on --surface-page (dataviz checks) */
	.s0 {
		--c: oklch(0.58 0.105 250);
	}
	.s1 {
		--c: oklch(0.66 0.13 48);
	}
	.s2 {
		--c: oklch(0.6 0.105 185);
	}
	.s3 {
		--c: oklch(0.56 0.11 300);
	}
	.s4 {
		--c: oklch(0.64 0.11 125);
	}
	.s5 {
		--c: oklch(0.5 0.11 20);
	}
	:global(.dark) .s0 {
		--c: oklch(0.68 0.105 248);
	}
	:global(.dark) .s1 {
		--c: oklch(0.69 0.12 50);
	}
	:global(.dark) .s2 {
		--c: oklch(0.69 0.105 185);
	}
	:global(.dark) .s3 {
		--c: oklch(0.63 0.11 300);
	}
	:global(.dark) .s4 {
		--c: oklch(0.7 0.11 125);
	}
	:global(.dark) .s5 {
		--c: oklch(0.58 0.12 20);
	}
</style>
