// ZInC: read ahead while typing (docs/29). A pasted text goes to zn at once, typed text after
// a second without keys; zn prefills it in its free time, so Send has only the tail left.
// One draft at a time: a newer one, a cleared box or a send cancels the one in flight.
// Nothing shows in the UI; every failure is silent (a draft is only a head start).

export type Draft = { content: string; conversation: string; attachments?: string[] };
/** POST the draft; `signal` aborts it (zn then ends the prefill). */
export type Post = (d: Draft, signal: AbortSignal) => Promise<unknown>;
export type Timers = { set: (f: () => void, ms: number) => unknown; clear: (t: unknown) => void };

export const IDLE_MS = 1000;
/** Typed text shorter than this is not worth a draft (a paste always is). */
export const MIN_TYPED = 24;

export class ReadAhead {
	private timer: unknown = null;
	private abort: AbortController | null = null;
	private last = '';

	constructor(
		private post: Post,
		private timers: Timers = { clear: (t) => clearTimeout(t as number), set: (f, ms) => setTimeout(f, ms) }
	) {}

	/** The box changed: a draft after IDLE_MS without another change. */
	typed(conversation: string, content: string, attachments?: string[]): void {
		this.stopTimer();
		if (content.trim().length < MIN_TYPED && !attachments?.length) return this.clear();
		this.timer = this.timers.set(() => this.fire(conversation, content, attachments), IDLE_MS);
	}

	/** A paste: now. */
	pasted(conversation: string, content: string, attachments?: string[]): void {
		this.stopTimer();
		if (content.trim() === '' && !attachments?.length) return this.clear();
		this.fire(conversation, content, attachments);
	}

	/** An attachment landed (image or document): pre-read it now. */
	attached(conversation: string, content: string, attachments: string[]): void {
		this.stopTimer();
		this.fire(conversation, content, attachments);
	}

	/** The box was emptied or sent: no draft, the one in flight ends. */
	clear(): void {
		this.stopTimer();
		this.abort?.abort();
		this.abort = null;
		this.last = '';
	}

	private stopTimer() {
		if (this.timer !== null) this.timers.clear(this.timer);
		this.timer = null;
	}

	private fire(conversation: string, content: string, attachments?: string[]) {
		this.timer = null;
		const key = `${conversation}\n${content}\n${(attachments ?? []).join(',')}`;
		if (key === this.last) return;
		this.last = key;
		this.abort?.abort();
		const ctl = (this.abort = new AbortController());
		this.post({ content, conversation, attachments }, ctl.signal).catch(() => {});
	}
}
