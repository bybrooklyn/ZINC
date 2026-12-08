import { AttachmentType, FileTypeCategory } from '#lib/enums/index.ts';
import type { DatabaseMessageExtraImageFile } from '#lib/types/index.ts';
import { getFileTypeCategory, getFileTypeCategoryByExtension } from '#lib/utils/index.ts';

function getUploadedFileCategory(uploadedFile: ChatUploadedFile): FileTypeCategory | null {
	// First try MIME type
	const categoryByMime = getFileTypeCategory(uploadedFile.type);

	if (categoryByMime) {
		return categoryByMime;
	}

	// Fallback to extension (browsers don't always provide correct MIME types)
	return getFileTypeCategoryByExtension(uploadedFile.name);
}

export function isTextFile(
	attachment?: DatabaseMessageExtra,
	uploadedFile?: ChatUploadedFile
): boolean {
	if (uploadedFile) {
		return getUploadedFileCategory(uploadedFile) === FileTypeCategory.TEXT;
	}

	if (attachment) {
		return (
			attachment.type === AttachmentType.TEXT || attachment.type === AttachmentType.LEGACY_CONTEXT
		);
	}

	return false;
}

export function isImageFile(
	attachment?: DatabaseMessageExtra,
	uploadedFile?: ChatUploadedFile
): boolean {
	if (uploadedFile) {
		return getUploadedFileCategory(uploadedFile) === FileTypeCategory.IMAGE;
	}

	if (attachment) {
		return attachment.type === AttachmentType.IMAGE;
	}

	return false;
}

export function isPdfFile(
	attachment?: DatabaseMessageExtra,
	uploadedFile?: ChatUploadedFile
): boolean {
	if (uploadedFile) {
		return getUploadedFileCategory(uploadedFile) === FileTypeCategory.PDF;
	}

	if (attachment) {
		return attachment.type === AttachmentType.PDF;
	}

	return false;
}

export function isAudioFile(
	attachment?: DatabaseMessageExtra,
	uploadedFile?: ChatUploadedFile
): boolean {
	if (uploadedFile) {
		return getUploadedFileCategory(uploadedFile) === FileTypeCategory.AUDIO;
	}

	if (attachment) {
		return attachment.type === AttachmentType.AUDIO;
	}

	return false;
}

export function isVideoFile(
	attachment?: DatabaseMessageExtra,
	uploadedFile?: ChatUploadedFile
): boolean {
	if (uploadedFile) {
		return getUploadedFileCategory(uploadedFile) === FileTypeCategory.VIDEO;
	}

	if (attachment) {
		return attachment.type === AttachmentType.VIDEO;
	}

	return false;
}
