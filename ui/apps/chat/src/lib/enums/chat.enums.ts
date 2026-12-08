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

export enum StreamConnectionState {
	LOST = 'lost',
	RESUMING = 'resuming',
	STREAMING = 'streaming'
}

export enum MessageRole {
	ASSISTANT = 'assistant',
	SYSTEM = 'system',
	TOOL = 'tool',
	USER = 'user'
}

export enum ContentPartType {
	IMAGE_URL = 'image_url',
	INPUT_AUDIO = 'input_audio',
	INPUT_VIDEO = 'input_video',
	TEXT = 'text'
}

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
