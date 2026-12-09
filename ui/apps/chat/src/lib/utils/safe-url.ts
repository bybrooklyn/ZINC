// Links from model output (which a fetched page can steer): http(s), mailto, #fragments and
// relative URLs only; javascript:, data: and the rest are dropped.
export function safeHref(url: unknown): string | null {
	if (typeof url !== 'string') return null;
	// browsers drop leading spaces and controls, and tabs and newlines anywhere, before the scheme
	// eslint-disable-next-line no-control-regex
	const bare = url.replace(/[\u0000- ]/g, '').toLowerCase();
	const scheme = /^([a-z][a-z0-9+.-]*):/.exec(bare);
	if (!scheme) return url.trim(); // relative, or a #fragment
	return ['http', 'https', 'mailto'].includes(scheme[1]) ? url.trim() : null;
}

export function escapeHtml(s: string): string {
	return s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

/** Text rendered as HTML when markdown processing fails: escaped first, so model output cannot inject markup. */
export function markdownFallbackHtml(markdown: string): string {
	return escapeHtml(markdown).replace(/\n/g, '<br>');
}
