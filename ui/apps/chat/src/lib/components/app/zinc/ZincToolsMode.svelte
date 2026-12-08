<script lang="ts">
	// ZInC: upstream's ChatFormPermissionMode for zn's tools: Auto runs every call, Manual asks
	// first (Allow / Always / Deny), Off sends none. Kept in zn's settings.
	import { buttonVariants } from '#lib/llama-ui/components/ui/button/index.ts';
	import * as DropdownMenu from '#lib/llama-ui/components/ui/dropdown-menu/index.ts';
	import { Check, Wrench } from '@lucide/svelte';
	import { CHAT_FORM_CONTROL_TEXT_CLASS, ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';

	let { disabled = false }: { disabled?: boolean } = $props();

	const MODES = [
		{ description: 'Runs every tool call without asking', label: 'Auto', value: 'auto' },
		{ description: 'Asks before every tool call', label: 'Manual', value: 'manual' },
		{ description: 'No web search, code or MCP tools', label: 'Tools off', value: 'off' }
	];
	let c = $derived(settingsStore.config);
	let mode = $derived(c.zincTools === false ? 'off' : ((c.zincToolMode as string) ?? 'auto'));

	function select(v: string) {
		settingsStore.updateMultipleConfig(v === 'off' ? { zincTools: false } : { zincToolMode: v, zincTools: true });
	}
</script>

<!-- just the mode's name, muted while it is the default: it stands out once changed -->
<DropdownMenu.Root>
	<DropdownMenu.Trigger
		aria-label="Tool permissions"
		class={[
			buttonVariants({ class: CHAT_FORM_CONTROL_TEXT_CLASS, size: 'xs', variant: 'ghost' }),
			mode === 'auto' && 'text-muted-foreground'
		]}
		{disabled}
	>
		<!-- ZInC: the wrench says it is the tools' mode -->
		<Wrench class="size-3.25 shrink-0 max-md:size-icon-md" />
		{MODES.find((m) => m.value === mode)?.label}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content align="end" class="w-64">
		{#each MODES as option (option.value)}
			<DropdownMenu.Item class="items-start rounded-md" onSelect={() => select(option.value)}>
				<!-- left of the title, on its line; kept in place unchecked so the titles line up -->
				<Check class={[ICON_CLASS_DEFAULT, 'mt-0.5 shrink-0', option.value !== mode && 'invisible']} />
				<span class="flex min-w-0 flex-1 flex-col">
					<span>{option.label}</span>
					<span class="text-caption text-muted-foreground">{option.description}</span>
				</span>
			</DropdownMenu.Item>
		{/each}
	</DropdownMenu.Content>
</DropdownMenu.Root>
