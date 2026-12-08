
import { BR_PATTERN, LI_PATTERN, LIST_PATTERN } from '#lib/constants/index.ts';
import type { Element, ElementContent, Root, Text } from 'hast';
import type { Plugin } from 'unified';
import { visit } from 'unist-util-visit';
import { visitParents } from 'unist-util-visit-parents';

function expandBrTags(value: string): ElementContent[] {
	const matches = [...value.matchAll(BR_PATTERN)];

	if (!matches.length) return [{ type: 'text', value } as Text];

	const result: ElementContent[] = [];

	let cursor = 0;

	for (const m of matches) {
		if (m.index! > cursor) {
			result.push({ type: 'text', value: value.slice(cursor, m.index) } as Text);
		}
		result.push({ children: [], properties: {}, tagName: 'br', type: 'element' } as Element);
		cursor = m.index! + m[0].length;
	}

	if (cursor < value.length) {
		result.push({ type: 'text', value: value.slice(cursor) } as Text);
	}

	return result;
}

function parseList(value: string): Element | null {
	const match = value.trim().match(LIST_PATTERN);

	if (!match) return null;

	const body = match[1];
	const items: ElementContent[] = [];

	let cursor = 0;

	for (const liMatch of body.matchAll(LI_PATTERN)) {
		// Reject if there's non-whitespace between list items
		if (body.slice(cursor, liMatch.index!).trim()) return null;
		items.push({
			children: expandBrTags(liMatch[1] ?? ''),
			properties: {},
			tagName: 'li',
			type: 'element'
		} as Element);
		cursor = liMatch.index! + liMatch[0].length;
	}

	// Reject if no items found or trailing garbage exists
	if (!items.length || body.slice(cursor).trim()) return null;

	return { children: items, properties: {}, tagName: 'ul', type: 'element' } as Element;
}

function processCell(cell: Element) {
	visitParents(cell, 'text', (textNode: Text, ancestors) => {
		const parent = ancestors[ancestors.length - 1];
		if (!parent || parent.type !== 'element') return;
		const parentEl = parent as Element;
		const siblings = parentEl.children as ElementContent[];
		const startIndex = siblings.indexOf(textNode as ElementContent);
		if (startIndex === -1) return;
		// Combine consecutive text nodes and <br> elements into one string
		let combined = '';
		let endIndex = startIndex;
		for (let i = startIndex; i < siblings.length; i++) {
			const sib = siblings[i];
			if (sib.type === 'text') {
				combined += (sib as Text).value;
				endIndex = i;
			} else if (sib.type === 'element' && (sib as Element).tagName === 'br') {
				combined += '\n';
				endIndex = i;
			} else {
				break;
			}
		}
		// Try parsing as list first (replaces entire combined range)
		const list = parseList(combined);
		if (list) {
			siblings.splice(startIndex, endIndex - startIndex + 1, list);
			return;
		}
		// Otherwise, just expand <br> tags in this text node
		const expanded = expandBrTags(textNode.value);
		if (expanded.length !== 1 || expanded[0] !== textNode) {
			siblings.splice(startIndex, 1, ...expanded);
		}
	});
}

export const rehypeRestoreTableHtml: Plugin<[], Root> = () => (tree) => {
	visit(tree, 'element', (node: Element) => {
		if (node.tagName === 'td' || node.tagName === 'th') {
			processCell(node);
		}
	});
};
