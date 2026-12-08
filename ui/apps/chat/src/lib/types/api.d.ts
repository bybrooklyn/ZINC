export interface ApiChatCompletionToolCall {
	index?: number;
	id?: string;
	type?: string;
	function?: { name?: string; arguments?: string };
}
