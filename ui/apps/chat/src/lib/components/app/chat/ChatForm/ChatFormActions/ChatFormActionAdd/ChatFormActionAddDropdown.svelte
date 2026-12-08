<script lang="ts">
	import { buttonVariants } from '#lib/llama-ui/components/ui/button/index.ts';
	import * as DropdownMenu from '#lib/llama-ui/components/ui/dropdown-menu/index.ts';
	import * as Tooltip from '#lib/llama-ui/components/ui/tooltip/index.ts';
	import { cn } from '#lib/llama-ui/components/ui/utils.ts';
	import { File, Folder, Plus } from '@lucide/svelte';
	import { ATTACHMENT_MENU_TEXT, ICON_CLASS_DEFAULT } from '#lib/constants/index.ts';
	import { getChatFormActionsContext } from '#lib/contexts/index.ts';

	interface Props {
		class?: string;
	}

	let { class: className = '' }: Props = $props();

	const chatFormActions = getChatFormActionsContext();
</script>

<div class="flex items-center gap-1 {className}">
	<DropdownMenu.Root>
		<!-- ignoreNonKeyboardFocus prevents the tooltip from flashing when the
		     menu closes and focus returns to the trigger -->
		<Tooltip.Root ignoreNonKeyboardFocus>
			<Tooltip.Trigger>
				{#snippet child({ props })}
					<DropdownMenu.Trigger
						{...props}
						class={cn(
							buttonVariants({ variant: 'ghost' }),
							'file-upload-button matte-key size-8 [--button-shadow:var(--elevation-key)] cursor-pointer rounded-full bg-background p-0 dark:bg-muted-foreground/15'
						)}
						disabled={chatFormActions.disabled}
					>
						<span class="sr-only">{ATTACHMENT_MENU_TEXT.TOOLTIP}</span>

						<Plus class={ICON_CLASS_DEFAULT} />
					</DropdownMenu.Trigger>
				{/snippet}
			</Tooltip.Trigger>

			<Tooltip.Content>
				<p>{ATTACHMENT_MENU_TEXT.TOOLTIP}</p>
			</Tooltip.Content>
		</Tooltip.Root>

		<DropdownMenu.Content align="start" class="w-52">
			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => chatFormActions.onFileUpload?.()}
			>
				<File class={ICON_CLASS_DEFAULT} />
				<span>{ATTACHMENT_MENU_TEXT.ADD_FILES}</span>
			</DropdownMenu.Item>

			<DropdownMenu.Item
				class="flex cursor-pointer items-center gap-2"
				onclick={() => chatFormActions.onFolderUpload?.()}
			>
				<Folder class={ICON_CLASS_DEFAULT} />
				<span>{ATTACHMENT_MENU_TEXT.ADD_FOLDER}</span>
			</DropdownMenu.Item>
		</DropdownMenu.Content>
	</DropdownMenu.Root>
</div>
