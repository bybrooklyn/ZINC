import { cubicOut } from 'svelte/easing';
import type { TransitionConfig } from 'svelte/transition';
import {
	SHEET_PAGE_FADE_IN_MS,
	SHEET_PAGE_FADE_OUT_MS
} from '../../../constants';

/** The page a sheet leaves, or its old title, fading out. */
export function sheetPageFadeOut(): TransitionConfig {
	return { css: (t) => `opacity: ${t}`, duration: SHEET_PAGE_FADE_OUT_MS };
}

/** What a sheet goes to fading in once the page it leaves is gone, sliding `x` px into place. */
export function sheetPageFadeIn(x = 0): TransitionConfig {
	return {
		css: (t, u) => `opacity: ${t}; transform: translateX(${u * x}px)`,
		delay: SHEET_PAGE_FADE_OUT_MS,
		duration: SHEET_PAGE_FADE_IN_MS,
		easing: cubicOut
	};
}
