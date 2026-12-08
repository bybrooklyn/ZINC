import { SVG } from '#lib/constants/index.ts';
import DOMPurify from 'dompurify';

DOMPurify.addHook('uponSanitizeAttribute', (_node, data) => {
	if (data.attrName === 'attributename' && /href$/i.test(data.attrValue.trim())) {
		data.keepAttr = false;
	}
});

export function sanitizeSvg(source: string): string {
	const trimmed = source.trim();

	if (!trimmed || trimmed.length > SVG.MAX_BYTES) return '';

	if (!trimmed.startsWith(SVG.TAG_PREFIX)) return '';

	const clean = DOMPurify.sanitize(trimmed, SVG.SANITIZE_CONFIG) as unknown as string;

	if (!clean || !clean.includes(SVG.TAG_PREFIX)) return '';

	return clean;
}
