<script lang="ts">
	// ZInC: a small key in the composer that opens a menu of choices (thinking level, tools),
	// styled as upstream's model picker key.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import * as DropdownMenu from '#lib/llama-ui/components/ui/dropdown-menu/index.ts';
	import { Check } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import type { Component } from 'svelte';

	interface Props {
		current: string;
		disabled?: boolean;
		icon: Component;
		items: { hint: string; label: string; value: string }[];
		label: string;
		muted?: boolean;
		onSelect: (value: string) => void;
		title: string;
	}
	let { current, disabled = false, icon: Icon, items, label, muted = false, onSelect, title }: Props =
		$props();
	let name = $derived(items.find((i) => i.value === current)?.label ?? '');
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger {disabled}>
		{#snippet child({ props })}
			<Button
				{...props}
				aria-label={label}
				class="h-6 gap-1 rounded-sm bg-transparent px-1.75 py-0 text-caption backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15 max-md:h-8"
				{title}
				variant="ghost"
			>
				<span class="flex items-center gap-1 {muted ? 'text-muted-foreground' : ''}">
					<Icon class="size-3.25 shrink-0 max-md:size-icon-md" />
					<span>{name}</span>
				</span>
			</Button>
		{/snippet}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content align="end" class="min-w-48">
		<div class="px-2 py-1 text-caption text-muted-foreground">{title}</div>

		{#each items as item (item.value)}
			<DropdownMenu.Item class="gap-3" onSelect={() => onSelect(item.value)}>
				{#if current === item.value}
					<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
				{:else}
					<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
				{/if}
				<span class="min-w-0 flex-1 truncate">{item.label}</span>
				<span class="shrink-0 text-caption text-muted-foreground opacity-60">{item.hint}</span>
			</DropdownMenu.Item>
		{/each}
	</DropdownMenu.Content>
</DropdownMenu.Root>
