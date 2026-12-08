<script lang="ts">
	import { ChatMessageActionIcons, ChatMessageUserBubble } from '#lib/components/app/chat/index.ts';
	import type { DatabaseMessage } from '#lib/types/index.ts';

	interface Props {
		class?: string;
		message: DatabaseMessage;
		isLastUserMessage?: boolean;
	}

	let { class: className = '', isLastUserMessage = false, message }: Props = $props();
</script>

<div
	aria-label="User message with actions"
	class="chat-message-user group flex flex-col items-end gap-2 {className}"
	role="group"
>
	<ChatMessageUserBubble attachments={message.extra} content={message.content} renderMarkdown />

	<div class={['max-w-4/5', !isLastUserMessage && 'message-meta']}>
		<ChatMessageActionIcons actionsPosition="right" justify="end" />
	</div>
</div>
