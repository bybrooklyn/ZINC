/**
 * The files in the ChatScreen form. ZInC: zn takes any file (images, documents, code,
 * archives, a folder's files) and reads it itself; images get a local preview, and small
 * text files their text for the /v1 fallback.
 */
import type { ChatUploadedFile } from '#lib/types/index.ts';

const TEXT_MAX = 1 << 20;

async function toUploaded(file: File): Promise<ChatUploadedFile> {
	const isImage = file.type.startsWith('image/');
	const isText = !isImage && file.size <= TEXT_MAX && (file.type.startsWith('text/') || file.type === '' || file.type.includes('json'));

	return {
		file,
		id: Math.random().toString(36).slice(2) + Date.now().toString(36),
		name: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
		preview: isImage ? URL.createObjectURL(file) : undefined,
		size: file.size,
		textContent: isText ? await file.text() : undefined,
		type: file.type
	};
}

export function useChatScreenFileUpload() {
	let uploadedFiles = $state<ChatUploadedFile[]>([]);

	async function handleFileUpload(files: File[]) {
		const added = await Promise.all(files.map(toUploaded));

		uploadedFiles = [...uploadedFiles, ...added];
	}

	function handleFileRemove(fileId: string) {
		uploadedFiles = uploadedFiles.filter((f) => f.id !== fileId);
	}

	return {
		handleFileRemove,
		handleFileUpload,
		get uploadedFiles() {
			return uploadedFiles;
		},
		set uploadedFiles(value) {
			uploadedFiles = value;
		}
	};
}
