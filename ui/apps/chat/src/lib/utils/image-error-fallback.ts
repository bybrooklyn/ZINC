import { escapeHtml, safeHref } from './safe-url';

export function getImageErrorFallbackHtml(src: string): string {
	const href = safeHref(src);
	const link = href === null ? '' : `<a href="${escapeHtml(href)}" target="_blank" rel="noopener noreferrer">(open link)</a>`;
	return `<div class="image-error-content">
		<span>Image cannot be displayed</span>
		${link}
	</div>`;
}
