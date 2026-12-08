<script lang="ts">
	// ZInC: upstream's context gauge (ContextGaugeDial and the basic ContextGaugePanel in its
	// popover, a drawer on a phone), fed by the last reply's timings and n_ctx from /props.
	import { buttonVariants } from '#lib/llama-ui/components/ui/button/index.ts';
	import * as Drawer from '#lib/llama-ui/components/ui/drawer/index.ts';
	import * as Popover from '#lib/llama-ui/components/ui/popover/index.ts';
	import * as Tooltip from '#lib/llama-ui/components/ui/tooltip/index.ts';
	import { cn } from '#lib/llama-ui/components/ui/utils.ts';
	import GlassKey from '#lib/components/app/actions/GlassKey.svelte';
	import { STATS_UNITS } from '#lib/constants/index.ts';
	import { conversationsStore, serverStore } from '#lib/stores/index.ts';

	// corner: a phone's glass key at the top right, as upstream's
	let { class: className = '', corner = false }: { class?: string; corner?: boolean } = $props();

	let open = $state(false);
	let t = $derived(conversationsStore.activeMessages.findLast((m) => m.timings)?.timings);
	let cached = $derived(t?.cache_n ?? 0);
	let read = $derived(t?.prompt_n ?? 0);
	let output = $derived(t?.predicted_n ?? 0);
	let used = $derived(cached + read + output);
	let limit = $derived(serverStore.nCtx);
	let percent = $derived(limit ? Math.min(100, (used / limit) * 100) : null);
	// one reading everywhere: the information colour at rest, then the warning and the danger
	let level = $derived(
		!percent ? 'text-muted-foreground' : percent >= 90 ? 'text-fg-danger' : percent >= 70 ? 'text-fg-warning' : 'text-fg-info'
	);
	const fmt = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : `${n}`);
	const share = (n: number) => (limit ? `${((n / limit) * 100).toFixed(1)}%` : '');
	let parts = $derived([
		{ color: 'bg-muted-foreground/60', label: 'Cached prompt', tokens: cached },
		{ color: 'bg-(--blue-550)', label: 'Prompt', tokens: read },
		{ color: 'bg-(--green-550)', label: 'Reply', tokens: output },
		{ color: 'bg-muted', label: 'Free', tokens: limit ? Math.max(0, limit - used) : 0 }
	]);
	let speeds = $derived([
		['Prefill speed', t?.prompt_n && t.prompt_ms ? (t.prompt_n / t.prompt_ms) * 1000 : null],
		['Decode speed', t?.predicted_n && t.predicted_ms ? (t.predicted_n / t.predicted_ms) * 1000 : null]
	] as const);
	let text = $derived(`Context: ${used.toLocaleString()}${limit ? ` / ${limit.toLocaleString()}` : ''} tokens`);
</script>

{#snippet dial(size: 'sm' | 'key')}
	{@const g = size === 'key' ? { c: 12, r: 8.5, s: 2, o: 0.2, v: 24, cls: 'size-6' } : { c: 16, r: 11, s: 3, o: 0.1, v: 32, cls: 'size-5' }}
	{@const C = 2 * Math.PI * g.r}
	<svg class={g.cls} fill="none" viewBox="0 0 {g.v} {g.v}">
		<circle cx={g.c} cy={g.c} r={g.r} stroke="currentColor" stroke-opacity={g.o} stroke-width={g.s} />
		<circle
			class="transition-colors duration-300 {level}"
			cx={g.c}
			cy={g.c}
			r={g.r}
			stroke="currentColor"
			stroke-dasharray={C}
			stroke-dashoffset={C * (1 - (percent ?? 0) / 100)}
			stroke-linecap="round"
			stroke-width={g.s}
			transform="rotate(-90 {g.c} {g.c})"
		/>
	</svg>
{/snippet}

{#snippet panel(inDrawer: boolean)}
	<div class={['flex flex-col gap-3', inDrawer && 'px-4 pb-4 max-md:gap-4']}>
		<div class="flex items-center gap-2">
			{#if !inDrawer}<span class="font-medium">Context</span><span class="text-muted-foreground">·</span>{/if}
			<span class="font-mono text-muted-foreground">{fmt(used)} / {limit ? fmt(limit) : '-'}</span>
		</div>
		{#if limit}
			<div class="flex justify-between text-caption text-muted-foreground max-md:text-body-sm">
				<span><span class={level}>{Math.round(percent ?? 0)}%</span> used</span>
				<span><span class={level}>{fmt(Math.max(0, limit - used))}</span> remaining</span>
			</div>
			<div class="flex h-1.5 w-full gap-px overflow-hidden rounded-full bg-muted">
				{#each parts.slice(0, 3) as p (p.label)}
					{#if p.tokens > 0}
						<div style:width="{Math.max((p.tokens / limit) * 100, 1)}%" class="h-full shrink-0 {p.color}" title={p.label}></div>
					{/if}
				{/each}
			</div>
			<ul class="flex flex-col gap-2 pt-1 text-caption max-md:gap-3 max-md:text-body-sm">
				{#each parts as p (p.label)}
					<li class="flex items-center gap-2">
						<span aria-hidden="true" class={['size-2.5 shrink-0 rounded-[3px]', p.color, p.label === 'Free' && 'border border-border']}></span>
						<span class="min-w-0 flex-1 truncate text-muted-foreground">{p.label}</span>
						<span class="font-mono text-muted-foreground">{fmt(p.tokens)}</span>
						<span class="w-12 text-right font-mono font-medium">{share(p.tokens)}</span>
					</li>
				{/each}
			</ul>
		{:else}
			<div class="text-caption text-muted-foreground max-md:text-body-sm">No context info available</div>
		{/if}
		{#if speeds.some(([, v]) => v !== null)}
			<div class="mt-1 flex flex-col gap-2 border-t border-border/50 pt-4 text-caption max-md:text-body-sm">
				{#each speeds as [label, v] (label)}
					{#if v !== null}
						<div class="flex justify-between">
							<span class="text-muted-foreground">{label}</span>
							<span class="font-mono font-medium">{v.toFixed(2)} {STATS_UNITS.TOKENS_PER_SECOND}</span>
						</div>
					{/if}
				{/each}
			</div>
		{/if}
	</div>
{/snippet}

{#if corner}
	<GlassKey aria-expanded={open} aria-haspopup="dialog" class={className} label="Context usage" onclick={() => (open = !open)}>
		{@render dial('key')}
	</GlassKey>
	<Drawer.Root bind:open>
		<Drawer.Content>
			<Drawer.Header><Drawer.Title>Context</Drawer.Title></Drawer.Header>
			{@render panel(true)}
		</Drawer.Content>
	</Drawer.Root>
{:else}
	<Popover.Root bind:open>
		<Tooltip.Root>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<Popover.Trigger
						{...props}
						aria-label="Context usage"
						class={cn(buttonVariants({ variant: 'ghost' }), 'size-7 cursor-pointer rounded-full p-0', className)}
					>
						{@render dial('sm')}
					</Popover.Trigger>
				{/snippet}
			</Tooltip.Trigger>
			{#if !open}
				<Tooltip.Content><p>{text}</p></Tooltip.Content>
			{/if}
		</Tooltip.Root>
		<Popover.Content align="end" aria-label="Context" class="w-80 rounded-xl p-3 text-body-sm" role="dialog" side="bottom" sideOffset={8}>
			{@render panel(false)}
		</Popover.Content>
	</Popover.Root>
{/if}
