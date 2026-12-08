<script lang="ts">
	import { cn } from '../utils';
	import type { Snippet } from 'svelte';
	import type { HTMLAttributes } from 'svelte/elements';

	interface Props extends HTMLAttributes<HTMLDivElement> {
		children: Snippet;
	}

	let { children, class: className, ...restProps }: Props = $props();
</script>

<div
	class={cn(
		'flex w-fit items-center rounded-md shadow-(--button-shadow) *:shadow-none *:[--button-shadow:none] *:focus-visible:z-10',
		'[&>*:not(:first-child)]:rounded-l-none [&>*:not(:first-child)]:border-l-0 [&>*:not(:last-child)]:rounded-r-none [&>*:has(+[data-slot=button-group-separator])]:border-r-0',
		'[&>[data-variant=default]:not(:first-child)]:border-l [&>[data-variant=default]]:border-l-current/25 [&>[data-variant=destructive]:not(:first-child)]:border-l [&>[data-variant=destructive]]:border-l-current/25',
		'[&>[data-slot=button-group-separator]:has(+[data-variant=default],+[data-variant=destructive])]:hidden',
		className
	)}
	data-slot="button-group"
	{...restProps}
>
	{@render children()}
</div>
