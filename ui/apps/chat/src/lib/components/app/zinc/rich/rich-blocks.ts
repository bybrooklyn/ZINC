// ZInC: rich answers (opt-in, settings key zincRich). The model writes ```zinc-ui fenced blocks of
// one JSON object (src/server/rich.zig). A valid block renders as a component; anything else,
// or a block still streaming, stays in the markdown. Only whitelisted fields are copied out.

export type RichBlock =
	| { type: 'table'; title?: string; columns: string[]; rows: string[][] }
	| { type: 'chart'; title?: string; kind: 'bar' | 'line'; unit?: string; labels: string[]; series: { name: string; values: number[] }[] }
	| { type: 'card'; title?: string; items: { label: string; value: string }[] }
	| { type: 'steps'; title?: string; items: { text: string; done?: boolean }[] }
	| { type: 'buttons'; title?: string; items: { label: string; prompt: string }[] };

type Segment = { kind: 'markdown'; text: string } | { kind: 'rich'; block: RichBlock };

const RICH_LANG = 'zinc-ui';
export const LIMITS = { source: 20_000, text: 500, columns: 12, rows: 100, series: 6, labels: 60, items: 30, buttons: 6 };

class Invalid extends Error {}
const fail = (): never => {
	throw new Invalid();
};

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === 'object' && v !== null && !Array.isArray(v);
const has = (o: Obj, k: string) => Object.hasOwn(o, k);

/** Only `keys` may be present (`required` among them must be). */
function shape(v: unknown, keys: string[], required: string[]): Obj {
	if (!isObj(v)) fail();
	const o = v as Obj;
	for (const k of Object.keys(o)) if (!keys.includes(k)) fail();
	for (const k of required) if (!has(o, k)) fail();
	return o;
}

// controls (newlines become spaces) and bidi overrides, which could disguise a label or prompt
const STRIP = /[\u0000-\u001f\u007f-\u009f‎‏‪-‮⁦-⁩]/g;

/** Plain text: a string, or a finite number shown as written. */
function text(v: unknown, max = LIMITS.text): string {
	if (typeof v === 'number' && Number.isFinite(v)) return String(v);
	if (typeof v !== 'string') fail();
	const s = (v as string).replace(/\r?\n|\t/g, ' ').replace(STRIP, '');
	if (s.length > max) fail();
	return s;
}

function list(v: unknown, max: number, min = 1): unknown[] {
	if (!Array.isArray(v) || v.length < min || v.length > max) fail();
	return v as unknown[];
}

// a chart's numbers: finite and of a size a chart can show
const num = (v: unknown): number => (typeof v === 'number' && Math.abs(v) <= 1e15 ? v : fail());
const title = (o: Obj) => (has(o, 'title') ? { title: text(o.title) } : {});

function block(v: unknown): RichBlock {
	if (!isObj(v)) fail();
	switch ((v as Obj).type) {
		case 'table': {
			const o = shape(v, ['type', 'title', 'columns', 'rows'], ['columns', 'rows']);
			const columns = list(o.columns, LIMITS.columns).map((c) => text(c));
			const rows = list(o.rows, LIMITS.rows, 0).map((r) => {
				const cells = list(r, LIMITS.columns, 0).map((c) => (c === null ? '' : text(c)));
				return columns.map((_, i) => cells[i] ?? '');
			});
			return { type: 'table', ...title(o), columns, rows };
		}
		case 'chart': {
			const o = shape(v, ['type', 'title', 'kind', 'unit', 'labels', 'series'], ['kind', 'labels', 'series']);
			if (o.kind !== 'bar' && o.kind !== 'line') fail();
			const labels = list(o.labels, LIMITS.labels).map((l) => text(l, 80));
			const series = list(o.series, LIMITS.series).map((s) => {
				const x = shape(s, ['name', 'values'], ['values']);
				const values = list(x.values, LIMITS.labels).map(num);
				if (values.length !== labels.length) fail();
				return { name: has(x, 'name') ? text(x.name, 80) : '', values };
			});
			const unit = has(o, 'unit') ? { unit: text(o.unit, 20) } : {};
			return { type: 'chart', ...title(o), kind: o.kind as 'bar' | 'line', ...unit, labels, series };
		}
		case 'card': {
			const o = shape(v, ['type', 'title', 'items'], ['items']);
			const items = list(o.items, LIMITS.items).map((i) => {
				const x = shape(i, ['label', 'value'], ['label', 'value']);
				return { label: text(x.label), value: text(x.value) };
			});
			return { type: 'card', ...title(o), items };
		}
		case 'steps': {
			const o = shape(v, ['type', 'title', 'items'], ['items']);
			const items = list(o.items, LIMITS.items).map((i) => {
				const x = shape(i, ['text', 'done'], ['text']);
				if (has(x, 'done') && typeof x.done !== 'boolean') fail();
				return has(x, 'done') ? { text: text(x.text), done: x.done as boolean } : { text: text(x.text) };
			});
			return { type: 'steps', ...title(o), items };
		}
		case 'buttons': {
			const o = shape(v, ['type', 'title', 'items'], ['items']);
			const items = list(o.items, LIMITS.buttons).map((i) => {
				const x = shape(i, ['label', 'prompt'], ['label', 'prompt']);
				const label = text(x.label, 80);
				const prompt = text(x.prompt).trim();
				if (!label.trim() || !prompt) fail();
				return { label, prompt };
			});
			return { type: 'buttons', ...title(o), items };
		}
	}
	return fail();
}

// a number as people write one in a table: 1,234.5, -3, 12%, 4.2k, $9 (a column of these aligns right)
const NUMERIC = /^[-+]?[$€£]?\d[\d,]*(\.\d+)?\s?(%|[kKMBGT])?$/;

/** For each column: every filled cell is a number, and at least one is filled. */
export function numericColumns(columns: string[], rows: string[][]): boolean[] {
	return columns.map((_, j) => {
		const cells = rows.map((r) => r[j].trim()).filter(Boolean);
		return cells.length > 0 && cells.every((c) => NUMERIC.test(c));
	});
}

/** A block's JSON source as a RichBlock, or null when it is not one exactly. */
export function parseRichBlock(source: string): RichBlock | null {
	if (source.length > LIMITS.source) return null;
	try {
		return block(JSON.parse(source));
	} catch {
		// invalid, or anything else (too deep a nest): it renders, so it never throws
		return null;
	}
}

const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/;

/** Markdown and the valid, closed, top-level zinc-ui blocks in it, in order. */
export function splitRich(markdown: string): Segment[] {
	const lines = markdown.split('\n');
	const out: Segment[] = [];
	let buf: string[] = [];
	const flush = () => {
		const t = buf.join('\n');
		if (t.trim()) out.push({ kind: 'markdown', text: t });
		buf = [];
	};
	let i = 0;
	while (i < lines.length) {
		const open = FENCE.exec(lines[i].replace(/\r$/, ''));
		if (!open || (open[1][0] === '`' && open[2].includes('`'))) {
			buf.push(lines[i++]);
			continue;
		}
		const [mark, info] = [open[1], open[2].trim()];
		const close = new RegExp(`^ {0,3}${mark[0] === '`' ? '`' : '~'}{${mark.length},}[ \\t]*$`);
		let j = i + 1;
		while (j < lines.length && !close.test(lines[j].replace(/\r$/, ''))) j++;
		if (j >= lines.length) {
			// not closed yet (streaming) or never: the rest is markdown
			buf.push(...lines.slice(i));
			break;
		}
		const b = info.split(/\s+/)[0] === RICH_LANG ? parseRichBlock(lines.slice(i + 1, j).join('\n')) : null;
		if (b) {
			flush();
			out.push({ kind: 'rich', block: b });
		} else buf.push(...lines.slice(i, j + 1));
		i = j + 1;
	}
	flush();
	return out;
}
