<script lang="ts">
	import { DialogChatError, DialogConversationDelete } from '#lib/components/app/index.ts';
	import { ErrorDialogType } from '#lib/enums/index.ts';

	let { activeErrorDialog, handleDeleteConfirm, handleErrorDialogOpenChange, showDeleteDialog } =
		$props();
</script>

<DialogConversationDelete
	bind:open={showDeleteDialog}
	onCancel={() => (showDeleteDialog = false)}
	onConfirm={handleDeleteConfirm}
/>

<DialogChatError
	message={activeErrorDialog?.message ?? ''}
	onOpenChange={handleErrorDialogOpenChange}
	open={Boolean(activeErrorDialog)}
	type={activeErrorDialog?.type ?? ErrorDialogType.SERVER}
/>
