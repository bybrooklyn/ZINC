import { AttachmentType } from '#lib/enums/index.ts';
import type { ChatMessageTimings, ChatMessageType, ChatRole } from '#lib/types/chat.js';

export interface DatabaseConversation {
	currNode: string | null;
	id: string;
	lastModified: number;
	name: string;
}

export interface DatabaseMessageExtraImageFile {
	type: AttachmentType.IMAGE;
	name: string;
	size?: number;
	base64Url: string;
}

export interface DatabaseMessageExtraLegacyContext {
	type: AttachmentType.LEGACY_CONTEXT;
	name: string;
	size?: number;
	content: string;
}

export interface DatabaseMessageExtraTextFile {
	type: AttachmentType.TEXT;
	name: string;
	size?: number;
	content: string;
}

export type DatabaseMessageExtra =
	| DatabaseMessageExtraImageFile
	| DatabaseMessageExtraTextFile
	| DatabaseMessageExtraLegacyContext;

export interface DatabaseMessage {
	id: string;
	convId: string;
	type: ChatMessageType;
	timestamp: number;
	role: ChatRole;
	content: string;
	parent: string | null;
	thinking?: string;
	reasoningContent?: string;
	children: string[];
	extra?: DatabaseMessageExtra[];
	timings?: ChatMessageTimings;
	model?: string;
	/** ZInC: the tool calls zn ran for this reply */
	tools?: ToolStep[];
}

/** ZInC: a numbered source under the answer */
export interface Source {
	n: number;
	title: string;
	url: string;
}

/** ZInC: one tool call zn ran (docs/29's tool_start / tool_approval / tool_end) */
export interface ToolStep {
	id: string;
	name: string;
	args?: unknown;
	summary?: string;
	ok?: boolean;
	ms?: number;
	preview?: string;
	sources?: Source[];
	files?: { name: string; url: string }[];
	/** waiting for Allow / Deny / Always (manual mode) */
	waiting?: boolean;
	/** zn asks because untrusted content entered the turn */
	reason?: string;
}
