<script lang="ts">
	import { APP_NAME } from '#lib/constants/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';
	import { onMount } from 'svelte';

	onMount(async () => {
		await conversationsStore.initialize();
		conversationsStore.clearActiveConversation();
	});
</script>

<svelte:head>
	<title>{APP_NAME}</title>
</svelte:head>
