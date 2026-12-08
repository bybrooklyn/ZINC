<script lang="ts">
	// ZInC: the stats panel's button: top right on a desktop; on a phone a glass key in the corner
	// row, left of the context dial, so the header stays one row.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { Activity } from '@lucide/svelte';
	import GlassKey from '#lib/components/app/actions/GlassKey.svelte';
	import { deviceStore, uiStore } from '#lib/stores/index.ts';
	import { page } from '$app/state';
	import ZincStatsPanel from './ZincStatsPanel.svelte';

	const STATS_OPEN_KEY = 'zinc.statsOpen';

	let statsOpen = $state(globalThis.localStorage?.getItem(STATS_OPEN_KEY) === '1');

	function toggleStats() {
		statsOpen = !statsOpen;
		globalThis.localStorage?.setItem(STATS_OPEN_KEY, statsOpen ? '1' : '0');
	}
</script>

{#if deviceStore.isMobile}
	{#if !uiStore.isComposerExpanded}
		<GlassKey
			aria-pressed={statsOpen}
			class="sidebar-reveal-pin-top fixed top-(--corner-control-top) z-20 {page.params.id ? 'right-16' : 'right-4'}"
			icon={Activity}
			iconClass="size-5"
			label="System stats"
			onclick={toggleStats}
		/>
	{/if}
	{#if statsOpen}
		<div class="fixed top-[calc(var(--corner-control-top)+3.25rem)] right-3 left-3 z-40 flex justify-end">
			<ZincStatsPanel />
		</div>
	{/if}
{:else}
	<div class="fixed top-3 right-3 z-40 flex flex-col items-end gap-2" data-slot="zinc-toolbar">
		<div class="flex gap-1 rounded-md bg-background/80 backdrop-blur">
			<Button
				aria-label="System stats"
				aria-pressed={statsOpen}
				class="size-8 p-0 {statsOpen ? 'bg-muted-foreground/15' : ''}"
				onclick={toggleStats}
				title="System stats"
				variant="ghost"
			>
				<Activity class="size-4" />
			</Button>
		</div>

		{#if statsOpen}
			<ZincStatsPanel />
		{/if}
	</div>
{/if}
