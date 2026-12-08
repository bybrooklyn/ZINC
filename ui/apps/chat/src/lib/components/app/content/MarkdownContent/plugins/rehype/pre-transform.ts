import { CODE_BLOCK } from '#lib/constants/index.ts';
import type { Element, ElementContent, Root, Text } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';

export interface DiagramPreData {
	sourceCode: Element;
}

declare module 'hast' {
	interface ElementData {
		sourceCode?: Element;
	}
}

function extractText(node: ElementContent): string {
	if (node.type === 'text') return node.value;

	if (node.type === 'element') {
		return (node.children ?? []).map(extractText).join('');
	}

	return '';
}

export function createPreTransform(
	languages: string | string[],
	targetClass: string,
	contentGuard?: (text: string) => boolean
): Plugin<[], Root> {
	const codeClasses = (Array.isArray(languages) ? languages : [languages]).map(
		(language) => `${CODE_BLOCK.LANGUAGE_CLASS_PREFIX}${language}`
	);

	return () => {
		return (tree: Root) => {
			visit(tree, 'element', (node: Element, index, parent) => {
				if (node.tagName !== 'pre' || !parent || index === undefined) return;
				const codeElement = node.children.find(
					(child): child is Element => child.type === 'element' && child.tagName === 'code'
				);
				if (!codeElement) return;
				const className = codeElement.properties?.className;
				if (!Array.isArray(className)) return;
				const matches = className.some(
					(cls) => typeof cls === 'string' && codeClasses.includes(cls)
				);
				if (!matches) return;
				// Recursively extract text to handle nested spans from syntax highlighting
				const text = codeElement.children.map(extractText).join('').trim();
				if (!text) return;
				if (contentGuard && !contentGuard(text)) return;
				const pre: Element = {
					children: [{ type: 'text', value: text } as Text],
					// Keep the highlighted code element so the block can offer a source
					// view that matches the app code blocks without re highlighting.
					data: { sourceCode: codeElement } satisfies DiagramPreData,
					properties: {
						className: [targetClass]
					},
					tagName: 'pre',
					type: 'element'
				};
				(parent.children as ElementContent[])[index] = pre;
			});
		};
	};
}
