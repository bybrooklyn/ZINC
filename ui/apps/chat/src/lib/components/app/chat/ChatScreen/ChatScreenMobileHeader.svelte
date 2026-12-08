<script lang="ts">
	import { conversationsStore } from '#lib/stores/index.ts';

	const title = $derived(conversationsStore.activeConversation?.name || 'New chat');
</script>

<!-- a phone's chat header, between the corner keys (ZInC: two on the right): the chat's title -->
<div
	class="sidebar-reveal-pin-top pointer-events-none fixed top-(--corner-control-top) right-28 left-28 z-20 flex h-10 flex-col items-center justify-center text-center"
>
	<p class="w-full truncate text-body leading-5 font-semibold">{title}</p>
</div>
