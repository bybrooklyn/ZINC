/**
 * The phone sheets (settings, add to chat, the model picker): their sizes and their text. They are
 * built from @ggml-org/llama-ui/app/sheets.
 */

import { NEW_CHAT_LABEL } from './chat-tabs.constants';
import { SYSTEM_MESSAGE_PLACEHOLDER } from './ui.constants';
import { ColorMode } from '#lib/enums/ui.enums.ts';

/** A short sheet: as tall as its content, leaving the page visible above it. */
export const SHEET_SHORT_HEIGHT_CLASS = 'data-[vaul-drawer-direction=bottom]:max-h-[85dvh]';

/** Labels of the phone sidebar's pinned keys. */
export const SIDEBAR_KEYS_TEXT = {
	NEW_CHAT: NEW_CHAT_LABEL,
	SETTINGS: 'Settings'
} as const;
