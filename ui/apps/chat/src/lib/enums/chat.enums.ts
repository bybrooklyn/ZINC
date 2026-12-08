export enum ChatMessageStatsView {
	GENERATION = 'generation',
	READING = 'reading',
	SUMMARY = 'summary',
	TOOLS = 'tools'
}

export enum ChatMessageStatisticsMode {
	GENERATION = 'generation',
	READING = 'reading',
	SWITCHABLE = 'switchable'
}

/**
 * Connection state of a streamed completion, drives the resume status indicator.
 */
export enum StreamConnectionState {
	LOST = 'lost',
	RESUMING = 'resuming',
	STREAMING = 'streaming'
}

/**
 * Message roles for chat messages.
 */
export enum MessageRole {
	ASSISTANT = 'assistant',
	SYSTEM = 'system',
	TOOL = 'tool',
	USER = 'user'
}

/**
 * Content part types for API chat message content.
 */
export enum ContentPartType {
	IMAGE_URL = 'image_url',
	INPUT_AUDIO = 'input_audio',
	INPUT_VIDEO = 'input_video',
	TEXT = 'text'
}

/**
 * Error dialog types for displaying server/timeout errors.
 */
export enum ErrorDialogType {
	SERVER = 'server',
	TIMEOUT = 'timeout'
}

export enum ChatFormCommandAction {
	COMPACT = 'compact',
	CWD = 'cwd',
	MODEL = 'model',
	PROMPT = 'prompt',
	SYSTEM_MESSAGE = 'system-message'
}

export enum FileMentionEntryType {
	DIRECTORY = 'directory',
	FILE = 'file'
}
