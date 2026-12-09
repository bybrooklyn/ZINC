// Read ahead while typing: a paste goes at once, typed text after a pause, one draft at a time.
import { describe, expect, test } from 'bun:test';
import { IDLE_MS, MIN_TYPED, ReadAhead, type Draft, type Timers } from '../src/lib/components/app/zinc/read-ahead/read-ahead.ts';

function rig() {
	let now = 0;
	const due: { at: number; f: () => void; id: number }[] = [];
	let n = 0;
	const timers: Timers = {
		clear: (t) => {
			const i = due.findIndex((d) => d.id === t);
			if (i >= 0) due.splice(i, 1);
		},
		set: (f, ms) => {
			due.push({ at: now + ms, f, id: ++n });
			return n;
		}
	};
	const posts: { d: Draft; signal: AbortSignal }[] = [];
	const ra = new ReadAhead(async (d, signal) => void posts.push({ d, signal }), timers);
	const advance = (ms: number) => {
		now += ms;
		for (const d of due.filter((x) => x.at <= now)) {
			due.splice(due.indexOf(d), 1);
			d.f();
		}
	};
	return { advance, posts, ra };
}

const text = 'x'.repeat(MIN_TYPED);

describe('read ahead', () => {
	test('typed text goes after a pause, once; every key restarts the wait', () => {
		const { advance, posts, ra } = rig();
		ra.typed('c1', text);
		advance(IDLE_MS - 1);
		ra.typed('c1', text + 'y');
		advance(IDLE_MS - 1);
		expect(posts.length).toBe(0);
		advance(1);
		expect(posts.map((p) => p.d)).toEqual([{ content: text + 'y', conversation: 'c1' }]);
		ra.typed('c1', text + 'y'); // unchanged: nothing again
		advance(IDLE_MS);
		expect(posts.length).toBe(1);
	});
	test('a paste goes at once, short typing never', () => {
		const { advance, posts, ra } = rig();
		ra.pasted('new', 'a pasted paragraph');
		expect(posts.length).toBe(1);
		ra.typed('new', 'hi');
		advance(IDLE_MS * 2);
		expect(posts.length).toBe(1);
	});
	test('a newer draft, a cleared box and a send end the one in flight', () => {
		const { advance, posts, ra } = rig();
		ra.pasted('c', 'first draft text goes here');
		ra.pasted('c', 'first draft text goes here and more');
		expect(posts[0].signal.aborted).toBe(true);
		expect(posts[1].signal.aborted).toBe(false);
		ra.typed('c', ''); // emptied
		expect(posts[1].signal.aborted).toBe(true);
		ra.typed('c', text);
		ra.clear(); // sent before the pause ended
		advance(IDLE_MS * 2);
		expect(posts.length).toBe(2);
	});
	test('a failed post is silent', async () => {
		const ra = new ReadAhead(async () => Promise.reject(new Error('down')));
		ra.pasted('c', 'some pasted text here');
		await Promise.resolve();
		ra.clear();
	});
});
