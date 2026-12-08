import type { AttachmentType } from '#lib/enums/index.ts';

/**
 * Common utility types used across the application
 */

/**
 * Common utility types used across the application
 */

/**
 * Format for text attachments when copied to clipboard
 */
export interface ClipboardTextAttachment {
	type: typeof AttachmentType.TEXT;
	name: string;
	content: string;
}

/**
 * Format for MCP prompt attachments when copied to clipboard
 */
export interface ClipboardMcpPromptAttachment {
	type: typeof AttachmentType.MCP_PROMPT;
	name: string;
	serverName: string;
	promptName: string;
	content: string;
	arguments?: Record<string, string>;
}

/**
 * Union type for all clipboard attachment types
 */
export type ClipboardAttachment = ClipboardTextAttachment | ClipboardMcpPromptAttachment;

/**
 * Parsed result from clipboard content
 */
export interface ParsedClipboardContent {
	message: string;
	textAttachments: ClipboardTextAttachment[];
	mcpPromptAttachments: ClipboardMcpPromptAttachment[];
}
