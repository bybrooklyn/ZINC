<script lang="ts">
	// ZInC: an answer with rich answers on: its markdown with the valid zinc-ui blocks drawn as
	// components (rich-blocks.ts). Off, or with no block in it, it is MarkdownContent as before.
	import MarkdownContent from '#lib/components/app/content/MarkdownContent/MarkdownContent.svelte';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { DatabaseMessageExtra } from '#lib/types/database.js';
	import { splitRich } from './rich-blocks.ts';
	import RichBlock from './RichBlock.svelte';

	let { attachments, content }: { attachments?: DatabaseMessageExtra[]; content: string } = $props();

	const on = $derived(settingsStore.config[SETTINGS_KEYS.RICH] === true);
	const segments = $derived.by(() => {
		const s = on && content.includes('zinc-ui') ? splitRich(content) : [];
		return s.some((x) => x.kind === 'rich') ? s : null;
	});
</script>

{#if segments}
	<div class="rich-content">
		{#each segments as s, i (i)}
			{#if s.kind === 'rich'}
				<RichBlock block={s.block} />
			{:else}
				<MarkdownContent {attachments} content={s.text} />
			{/if}
		{/each}
	</div>
{:else}
	<MarkdownContent {attachments} {content} />
{/if}
