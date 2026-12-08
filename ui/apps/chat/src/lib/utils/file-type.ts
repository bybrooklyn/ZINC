// ZInC: zn sorts uploads itself (docs/29); this only picks the thumbnail
import { FileTypeCategory } from '#lib/enums/index.ts';

const BY_EXTENSION: [RegExp, FileTypeCategory][] = [
	[/\.(jpe?g|png|gif|webp|svg|heic|heif)$/, FileTypeCategory.IMAGE],
	[/\.(mp3|wav|ogg|m4a|opus)$/, FileTypeCategory.AUDIO],
	[/\.(mp4|webm|ogv|mov)$/, FileTypeCategory.VIDEO],
	[/\.pdf$/, FileTypeCategory.PDF]
];

export function getFileTypeCategory(mimeType: string): FileTypeCategory | null {
	const m = mimeType.trim().toLowerCase();
	if (m === 'application/pdf') return FileTypeCategory.PDF;
	const top = m.split('/')[0];
	if (top === 'image' || top === 'audio' || top === 'video' || top === 'text') return top as FileTypeCategory;
	return /json|xml|javascript|typescript|x-sh|yaml|toml/.test(m) ? FileTypeCategory.TEXT : null;
}

export function getFileTypeCategoryByExtension(filename: string): FileTypeCategory | null {
	const name = filename.toLowerCase();
	return BY_EXTENSION.find(([re]) => re.test(name))?.[1] ?? (name.includes('.') ? FileTypeCategory.TEXT : null);
}
