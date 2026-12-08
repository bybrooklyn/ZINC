// ZInC: a rich answer's button offers its prompt to the message box (ChatScreenForm takes it).
// Never sent by itself: text a web page steered the model into is seen before it goes.
export const offered = $state({ text: '' });

export function offerPrompt(text: string) {
	offered.text = text;
}

/** The prompt on offer, once. */
export function takePrompt(): string {
	const t = offered.text;
	offered.text = '';
	return t;
}
