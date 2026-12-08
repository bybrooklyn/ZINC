<script lang="ts">
	import { InsetList, InsetListRow, SheetHeader } from '#lib/llama-ui/components/app/sheets/index.ts';
	import { SHEET_CONTENT_CLASS } from '#lib/llama-ui/constants/index.ts';
	import * as Drawer from '#lib/llama-ui/components/ui/drawer/index.ts';
	import { Camera, File, Folder } from '@lucide/svelte';
	import { ATTACHMENT_MENU_TEXT, SHEET_SHORT_HEIGHT_CLASS } from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		class?: string;
		trigger: Snippet<[{ disabled: boolean; onclick?: () => void }]>;
	}

	let { class: className = '', trigger }: Props = $props();

	const chatFormActions = getChatFormActionsContext();

	let drawerOpen = $state(false);
	let cameraInput: HTMLInputElement | undefined = $state();

	function pick(action?: () => void) {
		drawerOpen = false;
		action?.();
	}

	function handleFilesSelect(event: Event) {
		const input = event.currentTarget as HTMLInputElement;
		const files = input.files ? Array.from(input.files) : [];
		input.value = '';
		if (files.length === 0) return;
		drawerOpen = false;
		chatFormActions.onFilesSelect?.(files);
	}
</script>

<!-- capture opens the camera on phones -->
<input
	bind:this={cameraInput}
	accept="image/*"
	capture="environment"
	class="hidden"
	onchange={handleFilesSelect}
	type="file"
/>

<div class="flex items-center gap-1 {className}">
	<Drawer.Root bind:open={drawerOpen}>
		{@render trigger({ disabled: chatFormActions.disabled, onclick: () => (drawerOpen = true) })}

		<Drawer.Content class="gap-0 {SHEET_SHORT_HEIGHT_CLASS} {SHEET_CONTENT_CLASS}">
			<SheetHeader title={ATTACHMENT_MENU_TEXT.ADD_TO_CHAT} />

			<Drawer.Description class="sr-only">{ATTACHMENT_MENU_TEXT.TOOLTIP}</Drawer.Description>

			<div class="flex flex-col gap-4 px-3 pb-[max(1rem,var(--safe-area-bottom))]">
				<InsetList>
					<InsetListRow icon={Camera} onclick={() => cameraInput?.click()}>
						{ATTACHMENT_MENU_TEXT.CAMERA}
					</InsetListRow>

					<InsetListRow icon={File} onclick={() => pick(chatFormActions.onFileUpload)}>
						{ATTACHMENT_MENU_TEXT.ADD_FILES}
					</InsetListRow>

					<InsetListRow icon={Folder} onclick={() => pick(chatFormActions.onFolderUpload)}>
						{ATTACHMENT_MENU_TEXT.ADD_FOLDER}
					</InsetListRow>
				</InsetList>
			</div>
		</Drawer.Content>
	</Drawer.Root>
</div>
