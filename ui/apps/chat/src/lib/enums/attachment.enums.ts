export enum AttachmentType {
	AUDIO = 'AUDIO',
	IMAGE = 'IMAGE',
	LEGACY_CONTEXT = 'context', // Legacy attachment type for backward compatibility
	MCP_PROMPT = 'MCP_PROMPT',
	MCP_RESOURCE = 'MCP_RESOURCE',
	PDF = 'PDF',
	TEXT = 'TEXT',
	VIDEO = 'VIDEO'
}

export enum AttachmentMenuItemId {
	AUDIO = 'audio',
	IMAGES = 'images',
	PDF = 'pdf',
	SYSTEM_MESSAGE = 'system-message',
	TEXT = 'text',
	VIDEO = 'video'
}

export enum AttachmentItemEnabledWhen {
	ALWAYS = 'always',
	HAS_AUDIO_MODALITY = 'hasAudioModality',
	HAS_VIDEO_MODALITY = 'hasVideoModality',
	HAS_VISION_MODALITY = 'hasVisionModality'
}

export enum AttachmentAction {
	FILE_UPLOAD = 'onFileUpload',
	SYSTEM_PROMPT_CLICK = 'onSystemPromptClick'
}
