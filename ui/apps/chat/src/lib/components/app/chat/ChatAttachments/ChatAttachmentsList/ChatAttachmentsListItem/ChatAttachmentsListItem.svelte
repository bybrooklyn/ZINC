<script lang="ts">
	import {
		ChatAttachmentsListItemThumbnailFile,
		ChatAttachmentsListItemThumbnailImage
	} from '#lib/components/app/index.ts';
	import type { ChatAttachmentDisplayItem } from '#lib/types/index.ts';

	interface Props {
		class?: string;
		imageClass?: string;
		imageHeight?: string;
		imageWidth?: string;
		item: ChatAttachmentDisplayItem;
		limitToSingleRow?: boolean;
		onFileRemove?: (fileId: string) => void;
		readonly?: boolean;
	}

	let {
		class: className = '',
		imageClass = '',
		imageHeight = 'h-24',
		imageWidth = 'w-auto',
		item,
		limitToSingleRow = false,
		onFileRemove,
		readonly = false
	}: Props = $props();

	const scrollClasses = $derived(limitToSingleRow ? 'first:ml-4 last:mr-4' : '');
	// Carousel items must keep their width; wrapped attachments (message bubbles)
	// shrink so wide images fit the bubble instead of overflowing it
	const layoutClasses = $derived(limitToSingleRow ? 'flex-shrink-0' : 'min-w-0');
</script>

{#if item.isImage && item.preview}
	<ChatAttachmentsListItemThumbnailImage
		class="{layoutClasses} cursor-pointer {scrollClasses} {className}"
		height={imageHeight}
		id={item.id}
		{imageClass}
		name={item.name}
		onRemove={onFileRemove}
		preview={item.preview}
		{readonly}
		width={imageWidth}
	/>
{:else}
	<ChatAttachmentsListItemThumbnailFile
		attachment={item.attachment}
		class="{layoutClasses} {scrollClasses} {className}"
		id={item.id}
		name={item.name}
		onRemove={onFileRemove}
		{readonly}
		size={item.size}
		textContent={item.textContent}
		uploadedFile={item.uploadedFile}
	/>
{/if}
