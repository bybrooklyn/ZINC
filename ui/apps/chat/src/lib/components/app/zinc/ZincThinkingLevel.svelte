<script lang="ts">
	// ZInC: the thinking level in the composer, where the model name was. Kept in zn's settings
	// (Off goes as enable_thinking: false, the others as reasoning_effort).
	import ZincMenu from './ZincMenu.svelte';
	import { Lightbulb, LightbulbOff } from '@lucide/svelte';
	import { settingsStore } from '#lib/stores/index.ts';

	let { disabled = false }: { disabled?: boolean } = $props();

	const LEVELS = [
		{ hint: 'Answer at once', label: 'Off', value: 'off' },
		{ hint: 'Think briefly', label: 'Low', value: 'low' },
		{ hint: 'The default', label: 'High', value: 'high' },
		{ hint: 'Think longest', label: 'Extra high', value: 'xhigh' }
	];
	let current = $derived((settingsStore.config.zincThinking as string) ?? 'high');
</script>

<ZincMenu
	{current}
	{disabled}
	icon={current === 'off' ? LightbulbOff : Lightbulb}
	items={LEVELS}
	label="Thinking level"
	muted={current === 'off'}
	onSelect={(v) => settingsStore.updateConfig('zincThinking', v)}
	title="Thinking"
/>
