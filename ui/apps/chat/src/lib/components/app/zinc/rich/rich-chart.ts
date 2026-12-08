// ZInC: a rich chart's geometry, in pixels of its width, from finite numbers only (RichChart).
import type { RichBlock } from './rich-blocks.ts';

type Chart = Extract<RichBlock, { type: 'chart' }>;

export const VIEW = { h: 220, left: 44, right: 8, top: 10, bottom: 26 };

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

export function layout(c: Chart, w = 600) {
	const { h, left, right, top, bottom } = VIEW;
	w = Math.max(w, 200);
	const all = c.series.flatMap((s) => s.values);
	const t = ticks(Math.min(...all), Math.max(...all));
	const [lo, hi] = [t[0], t.at(-1)!];
	const pw = w - left - right;
	const ph = h - top - bottom;
	const y = (v: number) => top + ph - ((v - lo) / (hi - lo)) * ph;
	const slot = pw / c.labels.length;
	const x = (i: number) => left + slot * (i + 0.5);
	const bw = (slot * 0.8) / c.series.length;
	const bars = c.series.flatMap((s, si) =>
		s.values.map((v, i) => {
			const [a, b] = [y(Math.max(v, 0)), y(Math.min(v, 0))];
			return { series: si, x: left + slot * i + slot * 0.1 + bw * si, y: a, w: bw, h: Math.max(b - a, 0.5) };
		})
	);
	const lines = c.series.map((s, si) => ({ series: si, points: s.values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(' ') }));
	// a label every 56 px at most, evenly picked
	const every = Math.ceil(c.labels.length / Math.max(2, Math.floor(pw / 56)));
	const xLabels = c.labels.flatMap((l, i) => (i % every ? [] : [{ x: x(i), text: l.length > 12 ? `${l.slice(0, 11)}…` : l }]));
	const yTicks = t.map((v) => ({ y: y(v), text: short(v) }));
	return { w, bars, lines, xLabels, yTicks, zero: y(0) };
}
