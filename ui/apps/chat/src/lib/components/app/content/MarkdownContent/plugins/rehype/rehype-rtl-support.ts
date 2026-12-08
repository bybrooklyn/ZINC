
import type { Element, Root } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';

export const rehypeRtlSupport: Plugin<[], Root> = () => {
	return (tree: Root) => {
		visit(tree, 'element', (node: Element) => {
			if (node.children && node.children.length > 0) {
				node.properties = {
					...node.properties,
					dir: 'auto'
				};
			}
		});
	};
};
