<script lang="ts">
	// ZInC: upstream's ChatFormActionReasoning, with zn's levels (kept in zn's settings; Off goes
	// as enable_thinking: false, the others as reasoning_effort).
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import * as Drawer from '#lib/llama-ui/components/ui/drawer/index.ts';
	import * as DropdownMenu from '#lib/llama-ui/components/ui/dropdown-menu/index.ts';
	import { Check, Lightbulb, LightbulbOff } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { deviceStore, settingsStore } from '#lib/stores/index.ts';

	let { disabled = false }: { disabled?: boolean } = $props();

	const LEVELS = [
		{ hint: 'Default: by the question', label: 'Auto', value: 'auto' },
		{ hint: 'Answers at once', label: 'Off', value: 'off' },
		{ hint: null, label: 'Low', value: 'low' },
		{ hint: null, label: 'Medium', value: 'medium' },
		{ hint: null, label: 'High', value: 'high' },
		{ hint: null, label: 'Extra High', value: 'xhigh' }
	];
	type Level = (typeof LEVELS)[number];

	let isOpen = $state(false);
	let current = $derived((settingsStore.config.zincThinking as string) ?? 'auto');
	let isOff = $derived(current === 'off');
	// a phone picks the level in a drawer, where a thumb reaches it
	let isMobile = $derived(deviceStore.isMobile);

	function select(level: Level): void {
		settingsStore.updateConfig('zincThinking', level.value);
		isOpen = false;
	}
</script>

{#snippet triggerLabel()}
	<span class="flex items-center gap-0.75 {isOff ? 'text-muted-foreground' : ''}">
		{#if isOff}
			<LightbulbOff class="size-3.25 max-md:size-icon-md shrink-0" />
		{:else}
			<Lightbulb class="size-3.25 max-md:size-icon-md shrink-0" />
		{/if}
		<span>{LEVELS.find((l) => l.value === current)?.label}</span>
	</span>
{/snippet}

{#snippet check(level: Level)}
	{#if current === level.value}
		<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
	{:else}
		<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
	{/if}
{/snippet}

{#if isMobile}
	<Button
		aria-label="Reasoning effort"
		class="h-auto gap-1 rounded-sm bg-transparent! px-1.75! py-1 text-caption backdrop-blur-none! max-md:h-8"
		{disabled}
		onclick={() => (isOpen = true)}
		variant="ghost"
	>
		{@render triggerLabel()}
	</Button>

	<Drawer.Root bind:open={isOpen}>
		<Drawer.Content>
			<Drawer.Header>
				<Drawer.Title>Reasoning effort</Drawer.Title>
			</Drawer.Header>

			<div class="flex flex-col px-2 pb-4">
				{#each LEVELS as level (level.value)}
					<button
						aria-pressed={current === level.value}
						class="flex min-h-11 w-full cursor-pointer items-center gap-3 rounded-md px-3 text-left text-body-sm transition-colors hover:bg-accent"
						onclick={() => select(level)}
						type="button"
					>
						{@render check(level)}
						<span class="min-w-0 flex-1 truncate">{level.label}</span>
						{#if level.hint}
							<span class="shrink-0 text-caption text-muted-foreground opacity-60">{level.hint}</span>
						{/if}
					</button>
				{/each}
			</div>
		</Drawer.Content>
	</Drawer.Root>
{:else}
	<DropdownMenu.Root>
		<DropdownMenu.Trigger {disabled}>
			{#snippet child({ props })}
				<Button
					{...props}
					aria-label="Reasoning effort"
					class="-mr-px h-6 min-w-6 gap-1 rounded-sm bg-transparent px-1.75! py-0 text-caption backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15"
					variant="ghost"
				>
					{@render triggerLabel()}
				</Button>
			{/snippet}
		</DropdownMenu.Trigger>

		<DropdownMenu.Content align="end" class="min-w-56">
			{#each LEVELS as level (level.value)}
				<DropdownMenu.Item class="gap-3" onSelect={() => select(level)}>
					{@render check(level)}
					<span class="min-w-0 flex-1 truncate">{level.label}</span>
					{#if level.hint}
						<span class="shrink-0 text-caption text-muted-foreground opacity-60">{level.hint}</span>
					{/if}
				</DropdownMenu.Item>
			{/each}
		</DropdownMenu.Content>
	</DropdownMenu.Root>
{/if}
