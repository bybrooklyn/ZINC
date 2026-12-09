<script lang="ts">
	// ZInC: one validated rich block (rich-blocks.ts), in the answer's own styles: the table is
	// the markdown's. Text only: every string is interpolated, never HTML; nothing links or loads.
	import { Check, Circle } from '@lucide/svelte';
	import MarkdownSurface from '#lib/components/app/content/MarkdownContent/MarkdownSurface.svelte';
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { numericColumns, type RichBlock } from './rich-blocks.ts';
	import { offerPrompt } from './rich-prompt.svelte.ts';
	import RichChart from './RichChart.svelte';

	let { block }: { block: RichBlock } = $props();
</script>

<div class="rich-block">
	{#if block.title}
		<div class="rich-title">{block.title}</div>
	{/if}

	{#if block.type === 'table'}
		{@const right = numericColumns(block.columns, block.rows)}
		<MarkdownSurface class="rich-table">
			<div class="table-wrapper">
				<table>
					<thead>
						<tr>
							{#each block.columns as c, i (i)}<th align={right[i] ? 'right' : undefined}>{c}</th>{/each}
						</tr>
					</thead>
					<tbody>
						{#each block.rows as r, i (i)}
							<tr>
								{#each r as c, j (j)}<td align={right[j] ? 'right' : undefined}>{c}</td>{/each}
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		</MarkdownSurface>
	{:else if block.type === 'chart'}
		<RichChart {block} />
	{:else if block.type === 'card'}
		<dl class="rich-surface rich-card">
			{#each block.items as it, i (i)}
				<div>
					<dt>{it.label}</dt>
					<dd>{it.value}</dd>
				</div>
			{/each}
		</dl>
	{:else if block.type === 'steps'}
		{@const checklist = block.items.some((s) => s.done !== undefined)}
		<ol class="rich-steps" class:checklist>
			{#each block.items as s, i (i)}
				<li class:done={s.done}>
					{#if checklist}
						<span class="mark" aria-label={s.done ? 'Done' : 'Not done'} role="img">
							{#if s.done}<Check />{:else}<Circle />{/if}
						</span>
					{/if}
					<span>{s.text}</span>
				</li>
			{/each}
		</ol>
	{:else if block.type === 'buttons'}
		<div class="rich-buttons">
			{#each block.items as b, i (i)}
				<Button onclick={() => offerPrompt(b.prompt)} size="sm" title={b.prompt} type="button" variant="outline">
					<span class="label">{b.label}</span>
				</Button>
			{/each}
		</div>
	{/if}
</div>

<style>
	/* the prose's rhythm: 1rem between blocks and paragraphs (margins collapse), none at the ends */
	.rich-block {
		display: flex;
		flex-direction: column;
		gap: 0.5rem;
		margin-block: 1rem;
		animation: rich-in 240ms ease-out;
	}
	:global(.rich-content) > .rich-block:first-child {
		margin-top: 0;
	}
	:global(.rich-content) > .rich-block:last-child {
		margin-bottom: 0;
	}
	/* a block that just closed while streaming fades in */
	@keyframes rich-in {
		from {
			opacity: 0;
			transform: translateY(4px);
		}
	}
	@media (prefers-reduced-motion: reduce) {
		.rich-block {
			animation: none;
		}
	}
	.rich-title {
		font-weight: 600;
	}
	.rich-block :global(.markdown-content.rich-table > .table-wrapper) {
		margin: 0;
	}
	/* the code blocks' surface */
	.rich-surface {
		margin: 0;
		padding: 0.875rem 1rem;
		border: 1px solid color-mix(in oklch, var(--line-default) 30%, transparent);
		border-radius: 0.75rem;
		background: var(--surface-code);
		box-shadow: 0 1px 2px 0 rgb(0 0 0 / 0.05);
	}
	.rich-card {
		display: grid;
		/* two columns on a phone, up to five on a desktop */
		grid-template-columns: repeat(auto-fill, minmax(8rem, 1fr));
		gap: 0.75rem 1.5rem;
	}
	.rich-card dt {
		font-size: 0.8125rem;
		color: var(--fg-muted);
	}
	.rich-card dd {
		margin: 0.125rem 0 0;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
		overflow-wrap: anywhere;
	}
	/* as the markdown's ordered list */
	.rich-steps {
		margin: 0 0 0 2rem;
		list-style-type: decimal;
	}
	.rich-steps li {
		margin-bottom: 0.25rem;
		padding-inline-start: 0.5rem;
		line-height: 1.75;
	}
	.rich-steps li::marker {
		color: var(--fg-muted);
	}
	.rich-steps.checklist {
		margin-inline-start: 0;
		list-style: none;
	}
	.rich-steps.checklist li {
		display: flex;
		gap: 0.5rem;
		align-items: flex-start;
		padding-inline-start: 0;
	}
	.mark {
		display: inline-flex;
		flex-shrink: 0;
		margin-top: 0.4rem;
		color: var(--fg-muted);
	}
	.mark :global(svg) {
		width: 1rem;
		height: 1rem;
	}
	li.done .mark {
		color: var(--fg-success);
	}
	.rich-buttons {
		display: flex;
		flex-wrap: wrap;
		gap: 0.5rem;
	}
	.rich-buttons :global(button) {
		max-width: 100%;
	}
	.label {
		overflow: hidden;
		text-overflow: ellipsis;
	}
</style>
