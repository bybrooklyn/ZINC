// ZInC: the same vectors as src/tok/headline.zig
import { describe, expect, test } from 'bun:test';
import { cleanLine, Headliner, HEADLINE_MAX } from './headline.ts';

const VECTORS: [string, string][] = [
	['Okay, so the user wants a story about a fox. Let me check the ending of the second paragraph carefully.\n', 'Checking the ending of the second paragraph carefully'],
	['1. **Analyze the Request:**\n   * Goal: a game\n', 'Analyze the Request'],
	['Hmm, I need to sketch the characters first, then plot.\n', 'Sketching the characters first'],
	['Wait, I should double-check the rules of the game before writing.\n', 'Double-checking the rules of the game before writing'],
	['```rust\nfn main() { println!("hi"); }\n```\nNow let me write the main loop for the renderer.\n', 'Writing the main loop for the renderer'],
	['████████████████████████████████████\n', ''],
	['### Plan the ending\n', 'Plan the ending'],
	['Step 3: Build the heart shape from points\n', 'Build the heart shape from points']
];

function run(src: string, chunk: number): string {
	const h = new Headliner();
	const parts = [...src];
	for (let i = 0; i < parts.length; i += chunk) h.feed(parts.slice(i, i + chunk).join(''));
	h.finish();
	return h.head;
}

describe('headline', () => {
	test('vectors, at any chunking', () => {
		for (const [src, want] of VECTORS) for (const chunk of [1, 3, 7, 4096]) expect(run(src, chunk)).toBe(want);
	});
	test('one clean line: no art, fences, markup or controls', () => {
		expect(cleanLine('  ```rust\n███ **bold** 思考は\x1b[31m日本語\t\x00で #1 | x ▓▒░ end  ')).toBe('rust bold 思考は[31m日本語 で 1 x end');
		const h = new Headliner();
		h.feed('█████ ████ ███████ █████ ████\n▓▓▒▒░░ ▓▓▒▒░░ ▓▓▒▒░░ ▓▓▒▒░░\n```\nlet x = 1; let y = 2; let z = 3;\n```\n');
		expect(h.head).toBe('');
		h.feed('I should consider every single one of the many possible ways the story could end for the fox in the forest tonight.\n');
		expect(h.head.length).toBeLessThanOrEqual(HEADLINE_MAX);
		expect(h.head.endsWith('…')).toBe(true);
	});
	test('feed reports a change once', () => {
		const h = new Headliner();
		expect(h.feed('Okay')).toBe(false);
		expect(h.feed(', so let me check the plan for the story.\n')).toBe(true);
		expect(h.feed('```\n')).toBe(false);
	});
});
