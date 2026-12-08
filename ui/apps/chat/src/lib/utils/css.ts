export function remToPx(rem: string): number {
	const val = parseFloat(rem);
	const fontSize = parseFloat(getComputedStyle(document.documentElement).fontSize);

	return val * fontSize;
}
