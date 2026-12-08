import type { ChatMessagePromptProgress, ChatRole } from './chat';
import type { ModelSidecar } from '#lib/constants/index.ts';
import type {
	ContentPartType,
	FileTypeAudio,
	ServerModelSource,
	ServerModelsSseEventType,
	ServerModelStatus,
	ServerRole
} from '#lib/enums/index.ts';

/**
 * Load stage reported by the /models/sse feed, in load order.
 */
export type ApiModelLoadStage = 'text_model' | 'spec_model' | 'mmproj_model';

export interface ApiChatCompletionToolCallFunctionDelta {
	name?: string;
	arguments?: string;
}

export interface ApiChatCompletionToolCallDelta {
	index?: number;
	id?: string;
	type?: string;
	function?: ApiChatCompletionToolCallFunctionDelta;
}

export interface ApiChatCompletionToolCall extends ApiChatCompletionToolCallDelta {
	function?: ApiChatCompletionToolCallFunctionDelta & { arguments?: string };
}
