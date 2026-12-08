
import {
	DIAGRAM_VIEW_MODE_ATTR,
	DIAGRAM_VIEW_RENDERED,
	DIAGRAM_VIEW_SOURCE,
	MERMAID_BLOCK_CLASS,
	MERMAID_ERROR_CLASS,
	MERMAID_ID_ATTR,
	MERMAID_RENDERED_ATTR,
	MERMAID_SCROLL_CONTAINER_CLASS,
	MERMAID_SVG_PADDING_X_REM,
	MERMAID_SYNTAX_ATTR,
	MERMAID_WRAPPER_CLASS,
	PELE_SVG_CLASS,
	PELE_THEME_VARIABLES,
	SVG,
	TOGGLE_SOURCE_BTN_CLASS
} from '#lib/constants/index.ts';
import { BooleanString } from '#lib/enums/index.ts';
import { sanitizeSvg } from '#lib/utils/sanitize-svg.ts';
import { mountSvgShadow } from '#lib/utils/svg-shadow.ts';

export type DiagramAction = { copy: string } | { previewSvg: string };

// The width a diagram can take in its block: the scroll container's content box, less the
// svg's own horizontal padding. Undefined when the block isn't laid out (detached, hidden).
function diagramWidth(node: HTMLElement): number | undefined {
	const scroll = node.closest<HTMLElement>(`.${MERMAID_SCROLL_CONTAINER_CLASS}`);

	if (!scroll?.clientWidth) return undefined;

	const box = getComputedStyle(scroll);
	const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
	const width =
		scroll.clientWidth -
		parseFloat(box.paddingLeft) -
		parseFloat(box.paddingRight) -
		MERMAID_SVG_PADDING_X_REM * rem;

	return width > 0 ? width : undefined;
}

function unwrapLinks(root: HTMLElement) {
	for (const link of root.querySelectorAll('a')) link.replaceWith(...link.childNodes);
}

export async function renderMermaidDiagrams(container: HTMLElement) {
	const nodes = container.querySelectorAll<HTMLElement>(
		`pre.${MERMAID_BLOCK_CLASS}:not([${MERMAID_RENDERED_ATTR}])`
	);

	if (nodes.length === 0) return;

	// Mark nodes immediately to prevent duplicate renders if called again during streaming.
	// This avoids needing a guard that would block node discovery.
	nodes.forEach((node) => node.setAttribute(MERMAID_RENDERED_ATTR, BooleanString.TRUE));

	const { render } = await import('pele');

	// Pele measures labels with the font it is given, so wait until the page font is in
	await document.fonts?.ready;

	for (const node of nodes) {
		const source = node.getAttribute(MERMAID_SYNTAX_ATTR) ?? node.textContent ?? '';
		const id = node.getAttribute(MERMAID_ID_ATTR);
		try {
			const { svg } = render(source, {
				fontFamily: getComputedStyle(node).fontFamily,
				idPrefix: id ? id.replace(/[^\w-]/g, '_') : undefined,
				// narrow blocks (phones) may turn a left-to-right diagram top-to-bottom
				maxWidth: diagramWidth(node)
			});
			node.innerHTML = svg;
			unwrapLinks(node);
		} catch (error) {
			// the message quotes the diagram source, so it goes in as text
			const message = document.createElement('div');
			message.className = MERMAID_ERROR_CLASS;
			message.textContent = error instanceof Error ? error.message : String(error);
			node.replaceChildren(message);
		}
	}
}

export function withThemeColors(svgHtml: string): string {
	const svg = new DOMParser().parseFromString(svgHtml, 'image/svg+xml').documentElement;

	if (!(svg instanceof SVGElement) || !svg.classList.contains(PELE_SVG_CLASS)) return svgHtml;

	const theme = getComputedStyle(document.documentElement);

	for (const name of PELE_THEME_VARIABLES) {
		const value = theme.getPropertyValue(name).trim();
		if (value) svg.style.setProperty(name, value);
	}

	return new XMLSerializer().serializeToString(svg);
}

export function renderSvgDiagrams(container: HTMLElement) {
	const nodes = container.querySelectorAll<HTMLElement>(
		`pre.${SVG.BLOCK_CLASS}:not([${SVG.RENDERED_ATTR}])`
	);

	nodes.forEach((node) => {
		node.setAttribute(SVG.RENDERED_ATTR, BooleanString.TRUE);
		const source = node.getAttribute(SVG.SOURCE_ATTR) ?? node.textContent ?? '';
		const clean = sanitizeSvg(source);
		if (clean) {
			node.textContent = '';
			const host = document.createElement('div');
			node.appendChild(host);
			mountSvgShadow(host, clean, SVG.INLINE_SHADOW_STYLE);
		}
	});
}

export function toggleDiagramSource(target: HTMLElement): boolean {
	const toggleBtn = target.closest(`.${TOGGLE_SOURCE_BTN_CLASS}`);

	if (!toggleBtn) return false;

	const wrapper = toggleBtn.closest(`.${MERMAID_WRAPPER_CLASS}, .${SVG.WRAPPER_CLASS}`);

	if (!wrapper) return true;

	const isSource = wrapper.getAttribute(DIAGRAM_VIEW_MODE_ATTR) === DIAGRAM_VIEW_SOURCE;

	wrapper.setAttribute(
		DIAGRAM_VIEW_MODE_ATTR,
		isSource ? DIAGRAM_VIEW_RENDERED : DIAGRAM_VIEW_SOURCE
	);
	toggleBtn.setAttribute('aria-pressed', String(!isSource));

	return true;
}

export function getDiagramButtonAction(target: HTMLElement): DiagramAction | null {
	const isCopy = Boolean(target.closest('.copy-code-btn'));

	if (!isCopy && !target.closest('.preview-code-btn')) return null;

	const mermaidPre = target
		.closest(`.${MERMAID_WRAPPER_CLASS}`)
		?.querySelector<HTMLElement>(`pre.${MERMAID_BLOCK_CLASS}[${MERMAID_SYNTAX_ATTR}]`);

	if (mermaidPre) {
		if (isCopy) return { copy: mermaidPre.getAttribute(MERMAID_SYNTAX_ATTR) ?? '' };
		const svg = mermaidPre.querySelector('svg');
		return svg ? { previewSvg: svg.outerHTML } : null;
	}

	const svgPre = target
		.closest(`.${SVG.WRAPPER_CLASS}`)
		?.querySelector<HTMLElement>(`pre.${SVG.BLOCK_CLASS}[${SVG.SOURCE_ATTR}]`);

	if (!svgPre) return null;

	const source = svgPre.getAttribute(SVG.SOURCE_ATTR) ?? '';

	return isCopy ? { copy: source } : { previewSvg: sanitizeSvg(source) };
}
