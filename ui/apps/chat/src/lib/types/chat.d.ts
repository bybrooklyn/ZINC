import type { ApiChatCompletionToolCall } from './api';
import type { DatabaseMessage, DatabaseMessageExtra } from './database';
import type {
	AttachmentAction,
	AttachmentItemEnabledWhen,
	AttachmentMenuItemId,
	ChatFormCommandAction,
	ErrorDialogType,
	FileMentionEntryType,
	MessageRole
} from '#lib/enums/index.ts';
import type { Component } from 'svelte';

export interface ChatUploadedFile {
	id: string;
	name: string;
	size: number;
	type: string;
	file: File;
	preview?: string;
	textContent?: string;
	mcpPrompt?: {
		serverName: string;
		promptName: string;
		arguments?: Record<string, string>;
	};
	isLoading?: boolean;
	loadError?: string;
	/** A voice message recorded in the chat form. */
	voice?: ChatUploadedVoice;
}

/** What a voice message recorded in the chat form carries besides its WAV file. */
export interface ChatUploadedVoice {
	durationMs: number;
	peaks: number[];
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

export interface ChatMessagePromptProgress {
	cache: number;
	processed: number;
	time_ms: number;
	total: number;
}

export interface ChatMessageTimings {
	cache_n?: number;
	predicted_ms?: number;
	predicted_n?: number;
	prompt_ms?: number;
	prompt_n?: number;
	agentic?: ChatMessageAgenticTimings;
	/**
	 * Compaction nodes only: the summarization request that wrote the summary,
	 * kept apart from the prompt timings the post-compaction pre-encode stamps
	 * for the context gauge (those describe the reduced context, not the work
	 * the summary cost).
	 */
	compaction?: ChatMessageCompactionTimings;
}

export interface ChatMessageCompactionTimings {
	cache_n?: number;
	predicted_ms?: number;
	predicted_n?: number;
	prompt_ms?: number;
	prompt_n?: number;
}

export interface ChatMessageAgenticTimings {
	turns: number;
	toolCallsCount: number;
	toolsMs: number;
	toolCalls?: ChatMessageToolCallTiming[];
	perTurn?: ChatMessageAgenticTurnStats[];
	/** Wall time of the whole task, from the prompt to the last token, waits included. */
	totalMs?: number;
	llm: {
		predicted_n: number;
		predicted_ms: number;
		prompt_n: number;
		prompt_ms: number;
	};
}

export interface ChatMessageAgenticTurnStats {
	turn: number;
	llm: {
		predicted_n: number;
		predicted_ms: number;
		prompt_n: number;
		prompt_ms: number;
	};
	toolCalls: ChatMessageToolCallTiming[];
	toolsMs: number;
}

export interface ChatMessageToolCallTiming {
	/** The call's id; older messages lack it and the wall-clock times. */
	id?: string;
	name: string;
	duration_ms: number;
	success: boolean;
	/** Wall-clock start and end (ms since epoch), waits for approval included. */
	startedAt?: number;
	endedAt?: number;
}

/**
 * Options for getting attachment display items
 */
export interface AttachmentDisplayItemsOptions {
	uploadedFiles?: ChatUploadedFile[];
	attachments?: DatabaseMessageExtra[];
}

/**
 * A file or folder picked in the @-mention picker. `path` is the absolute
 * server-side path; `name` is the basename.
 */
export interface FileMentionEntry {
	path: string;
	name: string;
	type: FileMentionEntryType;
}

/**
 * Conversation-level message operations owned by ChatMessages (store calls + list
 * refresh + user-action notification), passed to each ChatMessage as a prop.
 */
export interface ChatMessageActions {
	copy: (message: DatabaseMessage) => void;
	regenerate: (message: DatabaseMessage) => void;
}

/**
 * Per-message actions and state. Set once per message in ChatMessage.svelte and
 * consumed by its descendants (action icons, branching controls).
 */
export interface ChatMessageActionsContext {
	copy: () => void;
}

/**
 * Actions and capability flags for the ChatForm add-menu. Set once in
 * ChatFormActions.svelte and consumed by its deep descendants (the add sheet
 * and dropdown) to avoid relaying them through props.
 */
export interface ChatFormActionsContext {
	readonly disabled: boolean;
	onFileUpload?: () => void;
	onFolderUpload?: () => void;
	/** Adds files picked outside the form's own file input, such as the camera. */
	onFilesSelect?: (files: File[]) => void;
}
