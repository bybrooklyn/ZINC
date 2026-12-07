<script lang="ts">
	// ZInC: the thinking level in the composer, where the model name was. Off goes as
	// enable_thinking: false, the others as reasoning_effort (zn serve: low, high, xhigh).
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as DropdownMenu from '@ggml-org/llama-ui/ui/dropdown-menu';
	import { Check, Lightbulb, LightbulbOff } from '@lucide/svelte';
	import { ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { ReasoningEffort } from '#lib/enums/index.ts';
	import { useReasoningMenu } from '#lib/hooks/use-reasoning-menu.svelte.ts';

	interface Props {
		disabled?: boolean;
	}

	let { disabled = false }: Props = $props();

	const LEVELS = [
		{ hint: 'Answer at once', label: 'Off', value: ReasoningEffort.OFF },
		{ hint: 'Think briefly', label: 'Low', value: ReasoningEffort.LOW },
		{ hint: 'The server default', label: 'High', value: ReasoningEffort.HIGH },
		{ hint: 'Think longest', label: 'Extra high', value: ReasoningEffort.XHIGH }
	];

	const reasoning = useReasoningMenu();

	// "Default" leaves it to the server, which thinks at high
	let current = $derived(
		reasoning.currentEffort === ReasoningEffort.DEFAULT
			? ReasoningEffort.HIGH
			: reasoning.currentEffort
	);
	let label = $derived(LEVELS.find((l) => l.value === current)?.label ?? 'High');
	let isOff = $derived(current === ReasoningEffort.OFF);
</script>

<DropdownMenu.Root>
	<DropdownMenu.Trigger {disabled}>
		{#snippet child({ props })}
			<Button
				{...props}
				aria-label="Thinking level"
				class="h-6 gap-1 rounded-sm bg-transparent px-1.75 py-0 text-caption backdrop-blur-none! hover:bg-muted-foreground/15 data-[state=open]:bg-muted-foreground/15 max-md:h-8"
				data-slot="zinc-thinking-level"
				title="Thinking level"
				variant="ghost"
			>
				<span class="flex items-center gap-1 {isOff ? 'text-muted-foreground' : ''}">
					{#if isOff}
						<LightbulbOff class="size-3.25 shrink-0 max-md:size-icon-md" />
					{:else}
						<Lightbulb class="size-3.25 shrink-0 max-md:size-icon-md" />
					{/if}

					<span>{label}</span>
				</span>
			</Button>
		{/snippet}
	</DropdownMenu.Trigger>

	<DropdownMenu.Content align="end" class="min-w-48">
		<div class="px-2 py-1 text-caption text-muted-foreground">Thinking</div>

		{#each LEVELS as level (level.value)}
			<DropdownMenu.Item
				class="gap-3"
				onSelect={() => reasoning.select({ label: level.label, value: level.value })}
			>
				{#if current === level.value}
					<Check class="{ICON_CLASS_DEFAULT} shrink-0 text-foreground" />
				{:else}
					<div class="{ICON_CLASS_DEFAULT} shrink-0"></div>
				{/if}

				<span class="min-w-0 flex-1 truncate">{level.label}</span>

				<span class="shrink-0 text-caption text-muted-foreground opacity-60">{level.hint}</span>
			</DropdownMenu.Item>
		{/each}
	</DropdownMenu.Content>
</DropdownMenu.Root>
