<script lang="ts">
	// ZInC: offered once: the old UI's chats, still in this browser, copied into zn.
	import { History } from '@lucide/svelte';
	import { DialogConfirmation } from '#lib/components/app/index.ts';
	import { conversationsStore } from '#lib/stores/index.ts';
</script>

<DialogConfirmation
	cancelText="No, thanks"
	confirmText="Import"
	description="This browser still holds {conversationsStore.oldChats.length === 1
		? 'a chat'
		: `${conversationsStore.oldChats.length} chats`} from the previous chat UI. Copy them into zn, so they show up here, on your other devices and in zn chat? They stay in the browser either way."
	icon={History}
	onCancel={() => conversationsStore.importOldChats(false)}
	onConfirm={() => conversationsStore.importOldChats(true)}
	open={true}
	title="Import old chats?"
/>
