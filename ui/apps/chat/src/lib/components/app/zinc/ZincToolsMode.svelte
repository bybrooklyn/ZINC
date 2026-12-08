<script lang="ts">
	// ZInC: zn's tools (web search, pages, code, files, MCP): off, auto (run every call) or
	// manual (each call waits for Allow / Deny / Always). Kept in zn's settings.
	import ZincMenu from './ZincMenu.svelte';
	import { Wrench } from '@lucide/svelte';
	import { settingsStore } from '#lib/stores/index.ts';

	let { disabled = false }: { disabled?: boolean } = $props();

	const MODES = [
		{ hint: 'No tools', label: 'Off', value: 'off' },
		{ hint: 'Run every call', label: 'Auto', value: 'auto' },
		{ hint: 'Ask before each', label: 'Manual', value: 'manual' }
	];
	let c = $derived(settingsStore.config);
	let current = $derived(c.zincTools === false ? 'off' : ((c.zincToolMode as string) ?? 'auto'));
</script>

<ZincMenu
	{current}
	{disabled}
	icon={Wrench}
	items={MODES}
	label="Tools"
	muted={current === 'off'}
	onSelect={(v) =>
		settingsStore.updateMultipleConfig(
			v === 'off' ? { zincTools: false } : { zincToolMode: v, zincTools: true }
		)}
	title="Tools"
/>
