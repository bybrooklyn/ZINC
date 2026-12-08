
import type { Element, Root } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';

export const rehypeEnhanceLinks: Plugin<[], Root> = () => {
	return (tree: Root) => {
		visit(tree, 'element', (node: Element) => {
			if (node.tagName !== 'a') return;
			const props = node.properties ?? {};
			// Only modify if href exists
			if (!props.href) return;
			props.target = '_blank';
			props.rel = ['noopener', 'noreferrer'];
			node.properties = props;
		});
	};
};
