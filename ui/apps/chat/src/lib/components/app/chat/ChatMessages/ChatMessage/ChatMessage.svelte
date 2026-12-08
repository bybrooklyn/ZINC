<script lang="ts">
	import { ChatMessageAssistant, ChatMessageUser } from '#lib/components/app/chat/index.ts';
	import { setChatMessageActionsContext } from '#lib/contexts/index.ts';
	import { MessageRole } from '#lib/enums/index.ts';
	import type { ChatMessageActions, DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		class?: string;
		chatActions: ChatMessageActions;
		message: DatabaseMessage;
		isLastAssistantMessage?: boolean;
		isLastUserMessage?: boolean;
	}

	let {
		chatActions,
		class: className = '',
		isLastAssistantMessage = false,
		isLastUserMessage = false,
		message
	}: Props = $props();

	setChatMessageActionsContext({
		copy: () => chatActions.copy(message)
	});
</script>

<div>
	{#if message.role === MessageRole.USER}
		<ChatMessageUser class={className} {isLastUserMessage} {message} />
	{:else}
		<ChatMessageAssistant
			class={className}
			{isLastAssistantMessage}
			{message}
			onRegenerate={() => chatActions.regenerate(message)}
		/>
	{/if}
</div>
