import type { DatabaseMessage, DatabaseMessageExtra } from './database';

export type ChatRole = 'user' | 'assistant' | 'system' | 'tool';
export type ChatMessageType = 'root' | 'text' | 'system' | string;

export interface ChatUploadedFile {
	id: string;
	name: string;
	size: number;
	type: string;
	file: File;
	preview?: string;
	textContent?: string;
	isLoading?: boolean;
	loadError?: string;
}

export interface ChatAttachmentDisplayItem {
	id: string;
	name: string;
	size?: number;
	preview?: string;
	isImage: boolean;
	isLoading?: boolean;
	loadError?: string;
	uploadedFile?: ChatUploadedFile;
	attachment?: DatabaseMessageExtra;
	attachmentIndex?: number;
	textContent?: string;
}

export interface ChatMessageTimings {
	cache_n?: number;
	predicted_ms?: number;
	predicted_n?: number;
	prompt_ms?: number;
	prompt_n?: number;
}

export interface AttachmentDisplayItemsOptions {
	uploadedFiles?: ChatUploadedFile[];
	attachments?: DatabaseMessageExtra[];
}

export interface ChatMessageActions {
	copy: (message: DatabaseMessage) => void;
	regenerate: (message: DatabaseMessage) => void;
}

export interface ChatMessageActionsContext {
	copy: () => void;
}

export interface ChatFormActionsContext {
	readonly disabled: boolean;
	onFileUpload?: () => void;
	onFolderUpload?: () => void;
	/** Adds files picked outside the form's own file input, such as the camera. */
	onFilesSelect?: (files: File[]) => void;
}
