// ZInC: a rich chart's geometry, in pixels of its width, from finite numbers only (RichChart).
// Marks after the dataviz specs: bars at most 24 px with a 2 px gap and a 4 px rounded data end,
// 2 px smooth lines (monotone, no overshoot), hairline grid.
import type { RichBlock } from './rich-blocks.ts';

type Chart = Extract<RichBlock, { type: 'chart' }>;

export const VIEW = { h: 228, left: 40, right: 8, top: 22, bottom: 24 };
const BAR_MAX = 24;
const GAP = 2;
/** value labels on the bars when there are at most this many */
const LABELLED = 8;

/** A few ticks on a 1/2/5 step that cover lo..hi and 0. */
export function ticks(lo: number, hi: number): number[] {
	lo = Math.min(lo, 0);
	hi = Math.max(hi, 0);
	if (hi === lo) hi = lo + 1;
	const raw = Math.max((hi - lo) / 5, 1e-9);
	const p = 10 ** Math.floor(Math.log10(raw));
	const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p;
	const out: number[] = [];
	for (let t = Math.floor(lo / step) * step; t <= hi + step * 1e-9 && out.length < 12; t += step) out.push(Number(t.toPrecision(12)));
	if (out.at(-1)! < hi) out.push(Number((out.at(-1)! + step).toPrecision(12)));
	return out;
}

/** "1.5k", "2M": short tick labels. */
export function short(n: number): string {
	const a = Math.abs(n);
	for (const [d, s] of [[1e9, 'B'], [1e6, 'M'], [1e3, 'k']] as const)
		if (a >= d) return `${Number((n / d).toPrecision(3))}${s}`;
	return String(Number(n.toPrecision(3)));
}

const f = (n: number) => n.toFixed(1);

/** A bar from the baseline y0 to y, its data end rounded. */
export function barPath(x: number, w: number, y: number, y0: number): string {
	const up = y <= y0;
	const r = Math.min(4, w / 2, Math.abs(y0 - y));
	const s = up ? 1 : -1;
	return `M${f(x)},${f(y0)}V${f(y + s * r)}Q${f(x)},${f(y)} ${f(x + r)},${f(y)}H${f(x + w - r)}Q${f(x + w)},${f(y)} ${f(x + w)},${f(y + s * r)}V${f(y0)}Z`;
}

/** A smooth line through points, monotone between them (Fritsch-Carlson), so it never overshoots. */
export function smooth(p: [number, number][]): string {
	if (p.length === 0) return '';
	if (p.length === 1) return `M${f(p[0][0])},${f(p[0][1])}`;
	const n = p.length;
	const d = p.slice(1).map((q, i) => (q[1] - p[i][1]) / (q[0] - p[i][0]));
	const t = p.map((_, i) => (i === 0 ? d[0] : i === n - 1 ? d[n - 2] : d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2));
	for (let i = 0; i < n - 1; i++) {
		if (d[i] === 0) {
			t[i] = t[i + 1] = 0;
			continue;
		}
		const [a, b] = [t[i] / d[i], t[i + 1] / d[i]];
		const s = a * a + b * b;
		if (s > 9) [t[i], t[i + 1]] = [(3 / Math.sqrt(s)) * a * d[i], (3 / Math.sqrt(s)) * b * d[i]];
	}
	let out = `M${f(p[0][0])},${f(p[0][1])}`;
	for (let i = 0; i < n - 1; i++) {
		const h = (p[i + 1][0] - p[i][0]) / 3;
		out += `C${f(p[i][0] + h)},${f(p[i][1] + t[i] * h)} ${f(p[i + 1][0] - h)},${f(p[i + 1][1] - t[i + 1] * h)} ${f(p[i + 1][0])},${f(p[i + 1][1])}`;
	}
	return out;
}

export function layout(c: Chart, w = 600) {
	w = Math.max(w, 200);
	const { h, left, right, top, bottom } = VIEW;
	const all = c.series.flatMap((s) => s.values);
	const t = ticks(Math.min(...all), Math.max(...all));
	const [lo, hi] = [t[0], t.at(-1)!];
	const pw = w - left - right;
	const ph = h - top - bottom;
	const y = (v: number) => top + ph - ((v - lo) / (hi - lo)) * ph;
	const n = c.labels.length;
	const slot = pw / n;
	const x = (i: number) => left + slot * (i + 0.5);
	const k = c.series.length;
	const bw = Math.max(2, Math.min(BAR_MAX, (slot * 0.7 - GAP * (k - 1)) / k));
	const group = bw * k + GAP * (k - 1);
	const bars = c.series.flatMap((s, si) =>
		s.values.map((v, i) => {
			const bx = x(i) - group / 2 + (bw + GAP) * si;
			return { series: si, i, x: bx, w: bw, d: barPath(bx, bw, y(v), y(0)), label: { x: bx + bw / 2, y: v >= 0 ? y(v) - 4 : y(v) + 12, text: short(v) } };
		})
	);
	const pts = c.series.map((s) => s.values.map((v, i) => [x(i), y(v)] as [number, number]));
	const lines = pts.map((p, si) => ({ series: si, d: smooth(p), area: k === 1 && p.length > 1 ? `${smooth(p)}L${f(p.at(-1)![0])},${f(y(0))}L${f(p[0][0])},${f(y(0))}Z` : '' }));
	// a label every 56 px at most, evenly picked
	const every = Math.ceil(n / Math.max(2, Math.floor(pw / 56)));
	const xLabels = c.labels.flatMap((l, i) => (i % every ? [] : [{ x: x(i), text: l.length > 12 ? `${l.slice(0, 11)}…` : l }]));
	const yTicks = t.map((v) => ({ y: y(v), text: short(v) }));
	// hover and tap: one slot a label, the tooltip over its highest point
	const slots = c.labels.map((_, i) => ({ x: left + slot * i, w: slot, cx: x(i), top: Math.min(...c.series.map((s) => y(Math.max(s.values[i], 0)))), points: pts.map((p) => p[i]) }));
	return { w, bars, labelled: c.kind === 'bar' && bars.length <= LABELLED && bw >= 16, lines, xLabels, yTicks, zero: y(0), slots };
}
