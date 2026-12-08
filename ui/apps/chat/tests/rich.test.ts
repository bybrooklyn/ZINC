// Rich answers: the zinc-ui parser, its fallbacks, inert payloads, and the prompt it must match.
import { describe, expect, test } from 'bun:test';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { LIMITS, numericColumns, parseRichBlock, splitRich } from '../src/lib/components/app/zinc/rich/rich-blocks.ts';
import { barPath, layout, short, smooth, ticks } from '../src/lib/components/app/zinc/rich/rich-chart.ts';

const fence = (v: unknown, lang = 'zinc-ui') => `\`\`\`${lang}\n${typeof v === 'string' ? v : JSON.stringify(v)}\n\`\`\``;
const table = { type: 'table', columns: ['A', 'B'], rows: [['x', 1]] };

describe('parseRichBlock', () => {
	test('each type', () => {
		expect(parseRichBlock(JSON.stringify(table))).toEqual({ type: 'table', columns: ['A', 'B'], rows: [['x', '1']] });
		expect(parseRichBlock('{"type":"chart","kind":"line","labels":["a","b"],"series":[{"values":[1,-2.5]}]}')).toEqual({
			type: 'chart',
			kind: 'line',
			labels: ['a', 'b'],
			series: [{ name: '', values: [1, -2.5] }]
		});
		expect(parseRichBlock('{"type":"chart","kind":"bar","unit":"tok/s","labels":["a"],"series":[{"name":"x","values":[2]}]}')).toEqual({
			type: 'chart',
			kind: 'bar',
			unit: 'tok/s',
			labels: ['a'],
			series: [{ name: 'x', values: [2] }]
		});
		expect(parseRichBlock('{"type":"card","title":"T","items":[{"label":"RAM","value":64}]}')).toEqual({ type: 'card', title: 'T', items: [{ label: 'RAM', value: '64' }] });
		expect(parseRichBlock('{"type":"steps","items":[{"text":"a","done":true},{"text":"b"}]}')).toEqual({ type: 'steps', items: [{ text: 'a', done: true }, { text: 'b' }] });
		expect(parseRichBlock('{"type":"buttons","items":[{"label":"More","prompt":" Tell me more "}]}')).toEqual({ type: 'buttons', items: [{ label: 'More', prompt: 'Tell me more' }] });
	});

	test('rows are padded and cut to the columns', () => {
		const b = parseRichBlock('{"type":"table","columns":["a","b"],"rows":[["1"],["1","2","3"],[null,"x"]]}');
		expect(b).toEqual({ type: 'table', columns: ['a', 'b'], rows: [['1', ''], ['1', '2'], ['', 'x']] });
	});

	test('anything off the whitelist is refused whole', () => {
		const bad = [
			'',
			'not json',
			'[1,2]',
			'"table"',
			'{"type":"html","html":"<b>x</b>"}',
			'{"type":"table","columns":["a"],"rows":[["x"]],"onclick":"alert(1)"}',
			'{"type":"table","columns":[],"rows":[]}',
			'{"type":"table","columns":[{"a":1}],"rows":[]}',
			'{"type":"table","columns":["a"]}',
			'{"type":"chart","kind":"pie","labels":["a"],"series":[{"values":[1]}]}',
			'{"type":"chart","kind":"bar","labels":["a","b"],"series":[{"values":[1]}]}',
			'{"type":"chart","kind":"bar","labels":["a"],"series":[{"values":["1"]}]}',
			'{"type":"chart","kind":"bar","labels":["a"],"series":[{"values":[1e400]}]}',
			'{"type":"chart","kind":"bar","unit":["tok/s"],"labels":["a"],"series":[{"values":[1]}]}',
			'{"type":"chart","kind":"bar","unit":"a very long unit name here","labels":["a"],"series":[{"values":[1]}]}',
			'{"type":"card","items":[{"label":"a"}]}',
			'{"type":"steps","items":[{"text":"a","done":"yes"}]}',
			'{"type":"buttons","items":[{"label":"a","prompt":"b","url":"https://x"}]}',
			'{"type":"buttons","items":[{"label":"a","prompt":"   "}]}',
			'{"type":"card","items":[{"label":"a","value":"b"}],"__proto__":{"x":1}}',
			'{"type":"card","title":{"toString":"x"},"items":[{"label":"a","value":"b"}]}',
			'['.repeat(9000) + ']'.repeat(9000),
			'['.repeat(9000)
		];
		for (const s of bad) expect(parseRichBlock(s)).toBeNull();
	});

	test('limits', () => {
		const rows = (n: number) => JSON.stringify({ type: 'table', columns: ['a'], rows: Array.from({ length: n }, () => ['x']) });
		expect(parseRichBlock(rows(LIMITS.rows))).not.toBeNull();
		expect(parseRichBlock(rows(LIMITS.rows + 1))).toBeNull();
		const items = (n: number) => JSON.stringify({ type: 'buttons', items: Array.from({ length: n }, () => ({ label: 'a', prompt: 'b' })) });
		expect(parseRichBlock(items(LIMITS.buttons + 1))).toBeNull();
		expect(parseRichBlock(JSON.stringify({ type: 'card', items: [{ label: 'a', value: 'x'.repeat(LIMITS.text + 1) }] }))).toBeNull();
		expect(parseRichBlock(' '.repeat(LIMITS.source) + JSON.stringify(table))).toBeNull();
	});

	test('controls and bidi overrides are taken out of text', () => {
		const b = parseRichBlock(JSON.stringify({ type: 'buttons', items: [{ label: 'Go‮\u0007', prompt: 'line one\nline two⁦' }] }));
		expect(b).toEqual({ type: 'buttons', items: [{ label: 'Go', prompt: 'line one line two' }] });
	});
});

describe('splitRich', () => {
	test('valid blocks split out, markdown around them kept', () => {
		const s = splitRich(`Before\n\n${fence(table)}\n\nAfter`);
		expect(s.map((x) => x.kind)).toEqual(['markdown', 'rich', 'markdown']);
		expect(s[0]).toEqual({ kind: 'markdown', text: 'Before\n' });
		expect(s[2]).toEqual({ kind: 'markdown', text: '\nAfter' });
	});

	test('invalid, unclosed, other-language and nested blocks stay markdown as written', () => {
		const cases = [
			`a\n${fence('{"type":"nope"}')}\nb`,
			`a\n${fence('{broken')}\nb`,
			`a\n${fence(table, 'json')}\nb`,
			`a\n\`\`\`zinc-ui\n${JSON.stringify(table)}`,
			`a\n\`\`\`\`markdown\n${fence(table)}\n\`\`\`\`\nb`,
			`a\n~~~\n${fence(table)}\n~~~\nb`
		];
		for (const md of cases) expect(splitRich(md)).toEqual([{ kind: 'markdown', text: md }]);
	});

	test('streaming: the block renders once closed', () => {
		const full = `Hi\n${fence(table)}`;
		expect(splitRich(full.slice(0, -3)).map((x) => x.kind)).toEqual(['markdown']);
		expect(splitRich(full).map((x) => x.kind)).toEqual(['markdown', 'rich']);
	});

	test('tilde fences, indent, CRLF and an info string with more words', () => {
		const md = `~~~~ zinc-ui extra\r\n${JSON.stringify(table)}\r\n~~~~\r\n   \`\`\`zinc-ui\n${JSON.stringify(table)}\n   \`\`\``;
		expect(splitRich(md).map((x) => x.kind)).toEqual(['rich', 'rich']);
	});

	test('a fence closed with text glued on stays markdown here (RichContent splits it first)', () => {
		expect(splitRich(`\`\`\`zinc-ui\n${JSON.stringify(table)}\n\`\`\`text`).map((x) => x.kind)).toEqual(['markdown']);
	});

	test('no markdown, no segments; markdown only, one', () => {
		expect(splitRich('')).toEqual([]);
		expect(splitRich('plain')).toEqual([{ kind: 'markdown', text: 'plain' }]);
	});
});

describe('XSS attempts stay text', () => {
	const payloads = ['<img src=x onerror=alert(1)>', '<script>alert(1)</script>', 'javascript:alert(1)', '"><svg onload=alert(1)>', '{{constructor.constructor("alert(1)")()}}'];
	test('strings pass through as the same text (the components interpolate them, never as HTML)', () => {
		for (const p of payloads) {
			const b = parseRichBlock(JSON.stringify({ type: 'card', title: p, items: [{ label: p, value: p }] }));
			expect(b).toEqual({ type: 'card', title: p, items: [{ label: p, value: p }] });
		}
	});

	const dir = join(import.meta.dir, '../src/lib/components/app/zinc/rich');
	const sources = readdirSync(dir).map((f) => [f, readFileSync(join(dir, f), 'utf8')] as const);
	test('the rich components have no way to raw HTML, links, loads or script', () => {
		expect(sources.length).toBeGreaterThanOrEqual(6);
		for (const [f, src] of sources) {
			for (const bad of ['{@html', 'innerHTML', 'outerHTML', 'insertAdjacentHTML', 'href=', 'src=', 'xlink:', 'fetch(', 'eval(', 'new Function', 'window.open', 'style={', 'style="{'])
				expect(`${f}: ${src.includes(bad) ? bad : ''}`).toBe(`${f}: `);
		}
	});
});

describe('chart geometry', () => {
	test('ticks cover the data and zero', () => {
		expect(ticks(3, 28)).toEqual([0, 10, 20, 30]);
		expect(ticks(-4, 9)).toEqual([-5, 0, 5, 10]);
		expect(ticks(12.8, 30.1)).toEqual([0, 10, 20, 30, 40]);
		expect(ticks(0, 0)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
		expect(ticks(1e-15, 2e-15).length).toBeLessThanOrEqual(12);
		expect(short(1500)).toBe('1.5k');
		expect(short(-2_000_000)).toBe('-2M');
	});

	test('every coordinate is a finite number', () => {
		const c = parseRichBlock('{"type":"chart","kind":"bar","labels":["a","b","c"],"series":[{"name":"x","values":[-1e15,0,1e15]},{"values":[0,0,0]}]}');
		if (c?.type !== 'chart') throw new Error('not a chart');
		for (const w of [200, 600, 1200]) {
			const g = layout(c, w);
			const nums = [...g.bars.flatMap((b) => [b.x, b.w, b.label.x, b.label.y]), ...g.yTicks.map((t) => t.y), g.zero, ...g.xLabels.map((l) => l.x), ...g.slots.flatMap((s) => [s.x, s.w, s.cx, s.top, ...s.points.flat()])];
			expect(nums.every(Number.isFinite)).toBe(true);
			expect([...g.bars.map((b) => b.d), ...g.lines.map((l) => l.d + l.area)].some((d) => /NaN|Infinity/.test(d))).toBe(false);
		}
	});

	test('bars: at most 24 px, 2 px apart in a group, data end rounded, values on few bars', () => {
		const c = parseRichBlock('{"type":"chart","kind":"bar","labels":["a","b"],"series":[{"values":[1,2]},{"values":[3,-4]}]}');
		if (c?.type !== 'chart') throw new Error('not a chart');
		const g = layout(c, 600);
		expect(g.bars.every((b) => b.w <= 24)).toBe(true);
		const [a0, a1] = [g.bars.find((b) => b.i === 0 && b.series === 0)!, g.bars.find((b) => b.i === 0 && b.series === 1)!];
		expect(a1.x - (a0.x + a0.w)).toBeCloseTo(2);
		expect(g.labelled).toBe(true);
		expect(barPath(0, 10, 20, 100)).toBe('M0.0,100.0V24.0Q0.0,20.0 4.0,20.0H6.0Q10.0,20.0 10.0,24.0V100.0Z');
		expect(barPath(0, 10, 120, 100)).toBe('M0.0,100.0V116.0Q0.0,120.0 4.0,120.0H6.0Q10.0,120.0 10.0,116.0V100.0Z');
	});

	test('smooth lines never overshoot their points', () => {
		const p: [number, number][] = [[0, 50], [10, 10], [20, 10], [30, 90], [40, 85]];
		const d = smooth(p);
		const ys = [...d.matchAll(/C([^C]+)/g)].flatMap((m) => m[1].trim().split(' ').map((q) => Number(q.split(',')[1])));
		expect(Math.min(...ys)).toBeGreaterThanOrEqual(10);
		expect(Math.max(...ys)).toBeLessThanOrEqual(90);
		expect(smooth([[1, 2]])).toBe('M1.0,2.0');
		expect(smooth([])).toBe('');
	});
});

describe('tables', () => {
	test('numeric columns align right: numbers, money, percent, k/M; a word makes a column text', () => {
		const cols = ['Name', 'n', 'Share', 'Mixed', 'Empty'];
		const rows = [
			['a', '1,234.5', '12%', '3', ''],
			['b', '-3', '4.2k', 'n/a', ''],
			['c', '$9', '0.5 M', '7', '']
		];
		expect(numericColumns(cols, rows)).toEqual([false, true, true, false, false]);
	});
});

test('the server prompt (src/server/rich.zig) names every type and its fields', () => {
	const zig = readFileSync(join(import.meta.dir, '../../../../src/server/rich.zig'), 'utf8');
	expect(zig).toContain('zinc-ui');
	for (const w of ['table:', 'columns', 'rows', 'chart:', '"bar"', '"line"', 'labels', 'series', 'values', 'unit', 'card:', 'label, value', 'steps:', 'text, done', 'buttons:', 'label, prompt'])
		expect(zig).toContain(w);
	for (const n of [LIMITS.columns, LIMITS.rows, LIMITS.series, LIMITS.labels, LIMITS.items, LIMITS.buttons]) expect(zig).toMatch(new RegExp(`at most (\\d+ \\w+ and )?${n}\\b`));
	// the prompt's own example is a valid block
	const ex = /```zinc-ui\n(.*)\n/.exec(zig.replace(/\n\s*\\\\/g, '\n'))?.[1];
	expect(ex && parseRichBlock(ex)).toBeTruthy();
});
