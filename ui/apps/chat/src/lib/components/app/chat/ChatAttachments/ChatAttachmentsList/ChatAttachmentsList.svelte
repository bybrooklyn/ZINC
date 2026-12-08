<script lang="ts">
	import { ChatAttachmentsListItem, ScrollCarousel } from '#lib/components/app/index.ts';
	import { ScrollCarouselVariant } from '#lib/enums/index.ts';
	import type {
		ChatAttachmentDisplayItem,
		ChatUploadedFile,
		DatabaseMessageExtra
	} from '#lib/types/index.ts';
	import { getAttachmentDisplayItems } from '#lib/utils/index.ts';
	import type { Snippet } from 'svelte';

	interface Props {
		class?: string;
		style?: string;
		// For ChatMessage - stored attachments
		attachments?: DatabaseMessageExtra[];
		readonly?: boolean;
		// For ChatForm - pending uploads
		onFileRemove?: (fileId: string) => void;
		uploadedFiles?: ChatUploadedFile[];
		// Image size customization
		imageClass?: string;
		imageHeight?: string;
		imageWidth?: string;
		// Limit display to single row with "+ X more" button
		limitToSingleRow?: boolean;
		/** Rendered before the attachments, e.g. the chat form's system message */
		leading?: Snippet;
	}

	let {
		attachments = [],
		class: className = '',
		// Default to small size for form previews
		imageClass = '',
		imageHeight = 'h-24',
		imageWidth = 'w-auto',
		leading,
		limitToSingleRow = false,
		onFileRemove,
		readonly = false,
		style = '',
		uploadedFiles = $bindable([])
	}: Props = $props();

	let carouselRef: ScrollCarousel | undefined = $state();

	let displayItems = $derived(getAttachmentDisplayItems({ attachments, uploadedFiles }));

	$effect(() => {
		if (carouselRef && displayItems.length) {
			carouselRef.resetScroll();
		}
	});
</script>

{#snippet attachmentitem(item: ChatAttachmentDisplayItem)}
	<ChatAttachmentsListItem
		{imageClass}
		{imageHeight}
		{imageWidth}
		{item}
		{limitToSingleRow}
		{onFileRemove}
		{readonly}
	/>
{/snippet}

{#if displayItems.length > 0 || leading}
	<div class={className} {style}>
		{#if limitToSingleRow}
			<ScrollCarousel bind:this={carouselRef} variant={ScrollCarouselVariant.CENTER}>
				{@render leading?.()}

				{#each displayItems as item (item.id)}
					{@render attachmentitem(item)}
				{/each}
			</ScrollCarousel>
		{:else}
			<div class="flex flex-wrap items-start justify-end gap-3">
				{@render leading?.()}

				{#each displayItems as item (item.id)}
					{@render attachmentitem(item)}
				{/each}
			</div>
		{/if}
	</div>
{/if}
