// bun test
import { expect, test } from 'bun:test';
import type { Root } from 'hast';
import { rehypeEnhanceLinks } from '../components/app/content/MarkdownContent/plugins/rehype/enhance-links';
import { getImageErrorFallbackHtml } from './image-error-fallback';
import { safeHref, markdownFallbackHtml } from './safe-url';

test('only http(s), mailto, fragments and relative links', () => {
	for (const ok of ['https://a.org/x', 'http://a', 'mailto:a@b.c', '#sec', '/zinc/files/1', 'img.png', '../x'])
		expect(safeHref(ok)).toBe(ok);
	for (const bad of ['javascript:alert(1)', ' JavaScript:alert(1)', 'java\tscript:alert(1)', 'data:text/html,x', 'vbscript:x', 'file:///etc/passwd'])
		expect(safeHref(bad)).toBeNull();
});

test('the image fallback escapes its link and drops unsafe ones', () => {
	expect(getImageErrorFallbackHtml('javascript:alert(1)')).not.toContain('href');
	const html = getImageErrorFallbackHtml('https://x/"onmouseover="alert(1)');
	expect(html).not.toContain('"onmouseover');
	expect(html).toContain('href="https://x/&#34;onmouseover=&#34;alert(1)"');
});

test('markdown fallback escapes markup before adding breaks', () => {
	expect(markdownFallbackHtml('<img src=x onerror=alert(1)>\nb')).toBe(
		'&#60;img src=x onerror=alert(1)&#62;<br>b'
	);
});

test('the remark pipeline throws on deeply nested blockquotes, so the fallback is reachable', async () => {
	// The app processor cannot load under bun test (Vite's import.meta.glob); this is the
	// same remark/rehype core it runs, and browsers throw where bun's larger stack does not.
	const { unified } = await import('unified');
	const { default: remarkParse } = await import('remark-parse');
	const { default: remarkGfm } = await import('remark-gfm');
	const { default: remarkRehype } = await import('remark-rehype');
	const { default: rehypeStringify } = await import('rehype-stringify');
	const proc = unified().use(remarkParse).use(remarkGfm).use(remarkRehype).use(rehypeStringify);
	const deep = '> '.repeat(100000) + 'x';
	let threw = false;
	try {
		const tree = proc.parse(deep);
		proc.stringify(await proc.run(tree));
	} catch {
		threw = true;
	}
	expect(threw).toBe(true);
});

test('markdown links: javascript: loses its href, https keeps it', () => {
	const a = (href: string) => ({ type: 'element' as const, tagName: 'a', properties: { href }, children: [] });
	const tree: Root = { type: 'root', children: [a('javascript:alert(1)'), a('https://ok.org')] };
	(rehypeEnhanceLinks as unknown as () => (t: Root) => void)()(tree);
	const [bad, good] = tree.children as ReturnType<typeof a>[];
	expect(bad.properties.href).toBeUndefined();
	expect(good.properties.href).toBe('https://ok.org');
	expect((good.properties as Record<string, unknown>).target).toBe('_blank');
});
