// ZInC: the shape of GET /zinc/stats (src/server/stats.zig) and its formatting.
// A field the server could not read is left out.

export interface ZincStats {
	cpu: { cores: number; utilization?: number; per_core: number[] };
	memory: {
		total: number;
		used: number;
		available: number;
		swap_total: number;
		swap_used: number;
		process_rss?: number;
		process_swap?: number;
	};
	gpu?: {
		vram_total?: number;
		vram_used?: number;
		vram_free?: number;
		utilization?: number;
		memory_utilization?: number;
		temperature_c?: number;
		power_w?: number;
		power_limit_w?: number;
	};
	engine: {
		model: string;
		loaded: boolean;
		generating: boolean;
		context: { used: number; limit: number };
		experts?: string;
		expert_cache?: { hits: number; lookups: number; fills: number; hit_rate?: number };
		last?: {
			prompt_tokens: number;
			cached_tokens: number;
			prefill_tok_s?: number;
			decode_tokens: number;
			decode_tok_s?: number;
		};
	};
}

export function bytes(n: number | undefined): string {
	if (n === undefined) return '–';
	const gib = n / 2 ** 30;
	return gib >= 1 ? `${gib.toFixed(1)} GiB` : `${(n / 2 ** 20).toFixed(0)} MiB`;
}

export function pct(f: number | undefined): string {
	return f === undefined ? '–' : `${Math.round(f * 100)}%`;
}

export function rate(r: number | undefined): string {
	return r === undefined ? '–' : `${r.toFixed(1)} tok/s`;
}
