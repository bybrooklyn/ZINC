<script lang="ts">
	import { APP_NAME, ROUTES } from '#lib/constants/index.ts';
	import { chatStore, conversationsStore } from '#lib/stores/index.ts';
	import { goto } from '#lib/utils/navigation.ts';
	import { resolve } from '$app/paths';
	import { page } from '$app/state';

	let chatId = $derived(page.params.id);
	let currentChatId: string | undefined = undefined;

	$effect(() => {
		if (!chatId || chatId === currentChatId) return;

		currentChatId = chatId;

		// a chat this page just created is already open
		if (conversationsStore.activeConversation?.id === chatId) return;

		const id = chatId;

		(async () => {
			await conversationsStore.initialize();

			if (!(await conversationsStore.loadConversation(id))) {
				await goto(resolve(ROUTES.START));

				return;
			}

			// ZInC: a reply still running in zn (after a reload or from another chat) streams on
			void chatStore.reattach(id);
		})();
	});
</script>

<svelte:head>
	<title>{conversationsStore.activeConversation?.name || 'Chat'} - {APP_NAME}</title>
</svelte:head>
