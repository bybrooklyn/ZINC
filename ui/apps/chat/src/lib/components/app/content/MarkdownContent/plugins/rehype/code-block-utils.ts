
import {
	CODE_BLOCK,
	CODE_BLOCK_CLASS,
	CODE_ICON_SVG,
	COPY_ICON_SVG,
	DIAGRAM_SOURCE_CLASS,
	PREVIEW_ICON_SVG,
	TOGGLE_SOURCE_BTN_CLASS
} from '#lib/constants/index.ts';
import type { Element, ElementContent } from 'hast';

export function createIconElement(svg: string): Element {
	return {
		children: [{ type: 'raw', value: svg } as unknown as ElementContent],
		properties: {},
		tagName: 'span',
		type: 'element'
	};
}

export function createButton(
	className: string,
	title: string,
	iconSvg: string,
	id: string,
	idAttribute: string,
	extraProperties: Record<string, string> = {}
): Element {
	return {
		children: [createIconElement(iconSvg)],
		properties: {
			className: [className],
			[idAttribute]: id,
			title,
			type: 'button',
			...extraProperties
		},
		tagName: 'button',
		type: 'element'
	};
}

export function createCopyButton(id: string, idAttribute: string, title: string = 'Copy'): Element {
	return createButton(CODE_BLOCK_CLASS.COPY_BTN, title, COPY_ICON_SVG, id, idAttribute);
}

export function createPreviewButton(
	id: string,
	idAttribute: string,
	title: string = 'Preview'
): Element {
	return createButton(CODE_BLOCK_CLASS.PREVIEW_BTN, title, PREVIEW_ICON_SVG, id, idAttribute);
}

export function createToggleSourceButton(
	id: string,
	idAttribute: string,
	title: string = 'Toggle source'
): Element {
	return createButton(TOGGLE_SOURCE_BTN_CLASS, title, CODE_ICON_SVG, id, idAttribute, {
		'aria-pressed': 'false'
	});
}

export function createSourceView(
	codeElement: Element | undefined,
	source: string,
	language: string
): Element {
	const code: Element = codeElement ?? {
		children: [{ type: 'text', value: source }],
		properties: {
			className: [CODE_BLOCK_CLASS.HLJS, `${CODE_BLOCK.LANGUAGE_CLASS_PREFIX}${language}`]
		},
		tagName: 'code',
		type: 'element'
	};

	return {
		children: [
			{
				children: [code],
				properties: {},
				tagName: 'pre',
				type: 'element'
			}
		],
		properties: { className: [DIAGRAM_SOURCE_CLASS, CODE_BLOCK_CLASS.SCROLL_CONTAINER] },
		tagName: 'div',
		type: 'element'
	};
}

export function createBlockHeader(
	language: string,
	id: string,
	idAttribute: string,
	actions: Element[],
	languageClassName: string = CODE_BLOCK_CLASS.LANGUAGE
): Element {
	return {
		children: [
			{
				children: [{ type: 'text', value: language }],
				properties: { className: [languageClassName] },
				tagName: 'span',
				type: 'element'
			},
			{
				children: actions,
				properties: { className: [CODE_BLOCK_CLASS.ACTIONS] },
				tagName: 'div',
				type: 'element'
			}
		],
		properties: { className: [CODE_BLOCK_CLASS.HEADER] },
		tagName: 'div',
		type: 'element'
	};
}

export function createScrollContainer(preElement: Element, scrollContainerClass: string): Element {
	return {
		children: [preElement],
		properties: { className: [scrollContainerClass] },
		tagName: 'div',
		type: 'element'
	};
}

export function createWrapper(
	header: Element,
	preElement: Element,
	wrapperClass: string,
	scrollContainerClass: string,
	additionalAttributes?: Record<string, string>,
	extraChildren: Element[] = []
): Element {
	return {
		children: [header, createScrollContainer(preElement, scrollContainerClass), ...extraChildren],
		properties: {
			className: [wrapperClass, CODE_BLOCK_CLASS.RELATIVE],
			...additionalAttributes
		} as Element['properties'],
		tagName: 'div',
		type: 'element'
	};
}

export function generateBlockId(prefix: string, windowKey: keyof Window): string {
	if (typeof window !== 'undefined') {
		const idx = window[windowKey] as number | undefined;
		const next = (idx ?? 0) + 1;
		(window as unknown as Record<string, number>)[windowKey] = next;
		return `${prefix}-${next}`;
	}

	// Fallback for SSR - use timestamp + random
	return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}
