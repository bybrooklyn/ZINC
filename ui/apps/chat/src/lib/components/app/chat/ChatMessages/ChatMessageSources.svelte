<script lang="ts">
	// ZInC: the numbered sources under an answer, as text links (the page's COEP blocks
	// remote icons).
	import type { Source } from '#lib/types/index.ts';

	let { sources }: { sources: Source[] } = $props();

	const list = $derived([...new Map(sources.map((s) => [s.n, s])).values()].sort((a, b) => a.n - b.n));
	const host = (u: string) => {
		try {
			return new URL(u).hostname.replace(/^www\./, '');
		} catch {
			return u;
		}
	};
	const safe = (u: string) => /^https?:/i.test(u);
</script>

<ol class="mt-1 flex flex-col gap-1 border-t border-border/60 pt-3 text-caption text-muted-foreground">
	{#each list as s (s.n)}
		<li class="flex min-w-0 gap-2">
			<span class="tabular-nums">{s.n}.</span>
			<a
				class="min-w-0 truncate hover:text-foreground hover:underline"
				href={safe(s.url) ? s.url : undefined}
				rel="noopener noreferrer"
				target="_blank"
			>
				{s.title || s.url} <span class="opacity-70">· {host(s.url)}</span>
			</a>
		</li>
	{/each}
</ol>
