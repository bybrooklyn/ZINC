import type { Element, Root } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';
import { safeHref } from '#lib/utils/safe-url.ts';

export const rehypeEnhanceLinks: Plugin<[], Root> = () => {
	return (tree: Root) => {
		visit(tree, 'element', (node: Element) => {
			if (node.tagName !== 'a') return;
			const props = node.properties ?? {};
			// Only modify if href exists
			if (!props.href) return;
			// javascript: and other schemes from model output lose the link (the text stays)
			if (safeHref(props.href) === null) {
				delete props.href;
				node.properties = props;
				return;
			}
			props.target = '_blank';
			props.rel = ['noopener', 'noreferrer'];
			node.properties = props;
		});
	};
};
