import { AttachmentType, FileTypeCategory } from '#lib/enums/index.ts';
import { getFileTypeCategory, getFileTypeCategoryByExtension } from '#lib/utils/index.ts';

export function getUploadedFileCategory(file: ChatUploadedFile): FileTypeCategory | null {
	// browsers don't always provide the MIME type
	return getFileTypeCategory(file.type) ?? getFileTypeCategoryByExtension(file.name);
}

const is = (category: FileTypeCategory, stored: (a: DatabaseMessageExtra) => boolean) =>
	(attachment?: DatabaseMessageExtra, uploadedFile?: ChatUploadedFile): boolean =>
		uploadedFile ? getUploadedFileCategory(uploadedFile) === category : !!attachment && stored(attachment);

export const isTextFile = is(FileTypeCategory.TEXT, (a) => a.type === AttachmentType.TEXT || a.type === AttachmentType.LEGACY_CONTEXT);
export const isImageFile = is(FileTypeCategory.IMAGE, (a) => a.type === AttachmentType.IMAGE);
export const isPdfFile = is(FileTypeCategory.PDF, () => false);
export const isAudioFile = is(FileTypeCategory.AUDIO, () => false);
export const isVideoFile = is(FileTypeCategory.VIDEO, () => false);
