import { HAPTIC_TAP_MS, MEDIA_QUERIES } from '#lib/constants/index.ts';

export function hapticTap(): void {
	if (typeof window === 'undefined' || !window.matchMedia(MEDIA_QUERIES.COARSE_POINTER).matches)
		return;

	if (typeof navigator.vibrate === 'function') {
		navigator.vibrate(HAPTIC_TAP_MS);
		return;
	}

	const label = document.createElement('label');
	const input = document.createElement('input');

	input.type = 'checkbox';
	input.setAttribute('switch', '');
	label.style.display = 'none';
	label.append(input);
	document.body.append(label);
	label.click();
	label.remove();
}
