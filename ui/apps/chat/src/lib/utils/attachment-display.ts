import { FileTypeCategory } from '#lib/enums/index.ts';
import type { AttachmentDisplayItemsOptions, ChatAttachmentDisplayItem } from '#lib/types/index.ts';
import { getUploadedFileCategory, isImageFile } from './attachment-type';

export function getAttachmentDisplayItems(
	options: AttachmentDisplayItemsOptions
): ChatAttachmentDisplayItem[] {
	const { attachments = [], uploadedFiles = [] } = options;
	const items: ChatAttachmentDisplayItem[] = [];

	// Add uploaded files (ChatForm)
	for (const file of uploadedFiles) {
		items.push({
			id: file.id,
			isImage: getUploadedFileCategory(file) === FileTypeCategory.IMAGE,
			isLoading: file.isLoading,
			loadError: file.loadError,
			name: file.name,
			preview: file.preview,
			size: file.size,
			textContent: file.textContent,
			uploadedFile: file
		});
	}

	// Add stored attachments (ChatMessage)
	for (const [index, attachment] of attachments.entries()) {
		const isImage = isImageFile(attachment);
		const preview = isImage && 'base64Url' in attachment ? attachment.base64Url : undefined;
		items.push({
			attachment,
			attachmentIndex: index,
			id: `attachment-${index}`,
			isImage,
			name: attachment.name,
			preview,
			size: 'size' in attachment ? attachment.size : undefined,
			textContent: 'content' in attachment ? attachment.content : undefined
		});
	}

	return items;
}
