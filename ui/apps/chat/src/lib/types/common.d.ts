import type { AttachmentType } from '#lib/enums/index.ts';



export interface ClipboardTextAttachment {
	type: typeof AttachmentType.TEXT;
	name: string;
	content: string;
}

export interface ClipboardMcpPromptAttachment {
	type: typeof AttachmentType.MCP_PROMPT;
	name: string;
	serverName: string;
	promptName: string;
	content: string;
	arguments?: Record<string, string>;
}

export type ClipboardAttachment = ClipboardTextAttachment | ClipboardMcpPromptAttachment;

export interface ParsedClipboardContent {
	message: string;
	textAttachments: ClipboardTextAttachment[];
	mcpPromptAttachments: ClipboardMcpPromptAttachment[];
}
