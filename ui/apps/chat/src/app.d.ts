// See https://svelte.dev/docs/kit/types#app.d.ts
// The types the components use without importing them.
import type {
	ChatAttachmentDisplayItem,
	ChatMessageTimings,
	ChatMessageType,
	ChatRole,
	ChatUploadedFile,
	DatabaseConversation,
	DatabaseMessage,
	DatabaseMessageExtra,
	DatabaseMessageExtraImageFile,
	DatabaseMessageExtraTextFile,
	SettingsConfigType,
	SettingsConfigValue,
	SettingsFieldConfig
} from '#lib/types/index.ts';

declare global {
	export {
		ChatAttachmentDisplayItem,
		ChatMessageTimings,
		ChatMessageType,
		ChatRole,
		ChatUploadedFile,
		DatabaseConversation,
		DatabaseMessage,
		DatabaseMessageExtra,
		DatabaseMessageExtraImageFile,
		DatabaseMessageExtraTextFile,
		SettingsConfigType,
		SettingsConfigValue,
		SettingsFieldConfig
	};
}

declare global {
	interface Window {
		idxCodeBlock?: number;
	}
}
