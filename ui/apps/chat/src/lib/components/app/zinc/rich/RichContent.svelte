<script lang="ts">
	// ZInC: an answer with rich answers on: its markdown with the valid zinc-ui blocks drawn as
	// components (rich-blocks.ts). Off, or with no block in it, it is MarkdownContent as before.
	import MarkdownContent from '#lib/components/app/content/MarkdownContent/MarkdownContent.svelte';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import { splitGluedClosingCodeFences } from '#lib/utils/index.ts';
	import type { ComponentProps } from 'svelte';
	import { splitRich } from './rich-blocks.ts';
	import RichBlock from './RichBlock.svelte';

	let { content, ...rest }: ComponentProps<typeof MarkdownContent> = $props();

	const on = $derived(settingsStore.config[SETTINGS_KEYS.RICH] === true);
	const segments = $derived.by(() => {
		// fences as MarkdownContent sees them (text glued to a closing fence goes to its own line)
		const s = on && content.includes('zinc-ui') ? splitRich(splitGluedClosingCodeFences(content)) : [];
		return s.some((x) => x.kind === 'rich') ? s : null;
	});
</script>

{#if segments}
	<div class="rich-content">
		{#each segments as s, i (i)}
			{#if s.kind === 'rich'}
				<RichBlock block={s.block} />
			{:else}
				<MarkdownContent {...rest} content={s.text} />
			{/if}
		{/each}
	</div>
{:else}
	<MarkdownContent {...rest} {content} />
{/if}
