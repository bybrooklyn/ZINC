<script lang="ts">
	// ZInC: a top-right button for the stats panel.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { Activity } from '@lucide/svelte';
	import ZincStatsPanel from './ZincStatsPanel.svelte';

	const STATS_OPEN_KEY = 'zinc.statsOpen';

	let statsOpen = $state(globalThis.localStorage?.getItem(STATS_OPEN_KEY) === '1');

	function toggleStats() {
		statsOpen = !statsOpen;
		globalThis.localStorage?.setItem(STATS_OPEN_KEY, statsOpen ? '1' : '0');
	}
</script>

<div
	class="fixed top-14 right-3 z-40 flex flex-col items-end gap-2 md:top-3"
	data-slot="zinc-toolbar"
>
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
