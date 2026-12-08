<script lang="ts">
	// A tool call waiting for approval (manual mode): Allow, Deny, or always allow this tool.
	import { Button } from '#lib/llama-ui/components/ui/button/index.ts';
	import { ShieldQuestion } from '@lucide/svelte';
	import { ChatMessageActionCard } from '#lib/components/app/index.ts';

	interface Props {
		toolName: string;
		/** The call's arguments, shown in full: what would actually run */
		args?: string;
		/** zn asks because untrusted content (a page, a file) entered the turn */
		untrusted?: boolean;
		onDecision: (decision: 'allow' | 'deny' | 'always') => void;
	}

	let { args, onDecision, toolName, untrusted = false }: Props = $props();
</script>

<ChatMessageActionCard icon={ShieldQuestion}>
	{#snippet message()}
		Allow use of <span class="font-semibold">{toolName}</span>?
		{#if untrusted}
			<span
				class="ml-1 rounded-sm bg-surface-warning px-1.5 py-0.5 text-caption text-fg-warning"
				title="A page or file in this turn could be steering the model">after untrusted content</span
			>
		{/if}
	{/snippet}

	{#snippet detail()}
		{#if args}
			<pre
				class="mb-3 max-h-40 overflow-auto rounded-md bg-(--surface-code) px-3 py-2 font-mono text-caption whitespace-pre-wrap break-words">{args}</pre>
		{/if}
	{/snippet}

	{#snippet actions()}
		<Button onclick={() => onDecision('allow')} size="sm" variant="outline">Allow once</Button>
		<Button onclick={() => onDecision('always')} size="sm" variant="outline">
			Always allow <span class="font-mono">{toolName}</span>
		</Button>
		<Button onclick={() => onDecision('deny')} size="sm" variant="ghost">Deny</Button>
	{/snippet}
</ChatMessageActionCard>
