import { UI_DATA_ATTRS } from '#lib/constants/index.ts';
import { BooleanString } from '#lib/enums/index.ts';
import githubLightCss from 'highlight.js/styles/github.css?inline';
import githubDarkCss from 'highlight.js/styles/github-dark.css?inline';

export function loadHighlightTheme(isDark: boolean): void {
	if (typeof document === 'undefined') return;

	const css = isDark ? githubDarkCss : githubLightCss;
	const styles = document.querySelectorAll<HTMLStyleElement>(
		`style[${UI_DATA_ATTRS.HIGHLIGHT_THEME_PREVIEW}]`
	);

	if (styles.length === 1 && styles[0].textContent === css) return;

	styles.forEach((style) => style.remove());

	const style = document.createElement('style');

	style.setAttribute(UI_DATA_ATTRS.HIGHLIGHT_THEME_PREVIEW, BooleanString.TRUE);
	style.textContent = css;

	document.head.appendChild(style);
}
