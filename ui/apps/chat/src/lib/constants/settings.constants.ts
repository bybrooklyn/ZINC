import { SETTINGS_KEYS } from './settings-keys.constants';
import { ColorMode } from '#lib/enums/index.ts';
import type { SettingsConfigValue } from '#lib/types/index.ts';

/** Every setting's value before the user changes it. */
export const SETTING_CONFIG_DEFAULT: Record<string, SettingsConfigValue> = {
	[SETTINGS_KEYS.ALWAYS_SHOW_MESSAGE_STATS]: false,
	[SETTINGS_KEYS.API_KEY]: '',
	[SETTINGS_KEYS.CUSTOM_CSS]: '',
	[SETTINGS_KEYS.DISABLE_AUTO_SCROLL]: false,
	[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS]: false,
	[SETTINGS_KEYS.NOTIFY]: false,
	[SETTINGS_KEYS.PASTE_LONG_TEXT_TO_FILE_LEN]: 2500,
	[SETTINGS_KEYS.RENDER_THINKING_AS_MARKDOWN]: true,
	[SETTINGS_KEYS.READ_AHEAD]: true,
	[SETTINGS_KEYS.RICH]: false,
	[SETTINGS_KEYS.RENDER_USER_CONTENT_AS_MARKDOWN]: true,
	[SETTINGS_KEYS.SEND_ON_ENTER]: true,
	[SETTINGS_KEYS.SHOW_MESSAGE_STATS]: true,
	[SETTINGS_KEYS.SHOW_WORK_IN_PROGRESS]: false,
	[SETTINGS_KEYS.SYSTEM_MESSAGE]: '',
	[SETTINGS_KEYS.THEME]: ColorMode.SYSTEM,
	// ZInC: kept in zn too
	zincPersonality: 'friendly',
	zincPersonalityText: '',
	zincPrompt: '',
	zincPromptApi: false,
	zincPromptOn: true,
	zincThinking: 'auto',
	zincToolMode: 'auto',
	zincTools: true,
	zincVerbosity: 'balanced'
};
