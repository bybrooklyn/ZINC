
import { SETTING_CONFIG_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ColorMode } from '#lib/enums/index.ts';
import { SettingsService } from '#lib/services/settings.service.ts';
import { json } from '#lib/services/zn.service.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { browser } from '$app/env';
import { setMode } from 'mode-watcher';

interface ZnPrompt {
	enabled: boolean;
	/** '' is zn's built-in text */
	text: string;
	personality: string;
	custom: string;
	verbosity: string;
	api: boolean;
}
interface ZnSettings {
	instructions: string;
	thinking: 'auto' | 'off' | 'low' | 'medium' | 'high' | 'xhigh';
	tools: { enabled: boolean; mode: 'auto' | 'manual' };
	theme: string;
	prompt?: ZnPrompt;
}
/** ZInC: the system prompt's settings, as zn keeps them in `prompt` */
const PROMPT_KEYS: Record<keyof ZnPrompt, string> = {
	api: 'zincPromptApi',
	custom: 'zincPersonalityText',
	enabled: 'zincPromptOn',
	personality: 'zincPersonality',
	text: 'zincPrompt',
	verbosity: 'zincVerbosity'
};
/** the keys zn keeps */
const SHARED = new Set<string>([SETTINGS_KEYS.SYSTEM_MESSAGE, SETTINGS_KEYS.THEME, 'zincThinking', 'zincTools', 'zincToolMode', ...Object.values(PROMPT_KEYS)]);

class SettingsStore {
	config = $state<SettingsConfigType>({ ...SETTING_CONFIG_DEFAULT });
	isInitialized = $state(false);
	private zn = false;
	/** zn's built-in system prompt: the field shows it while zn's own text is in use */
	promptDefault = $state('');

	initialize() {
		if (!browser) return;
		const { config } = SettingsService.loadConfig();
		this.config = { ...SETTING_CONFIG_DEFAULT, ...config };
		if (!(SETTINGS_KEYS.SEND_ON_ENTER in config) && deviceStore.isMobile) this.config[SETTINGS_KEYS.SEND_ON_ENTER] = false;
		setMode(this.config[SETTINGS_KEYS.THEME] as ColorMode);
		this.isInitialized = true;
		void this.pull();
	}

	/** zn's shared settings over the local ones, when this zn has them */
	private async pull() {
		try {
			const s = await json<ZnSettings>('/zinc/settings');
			this.zn = true;
			if (s.prompt) {
				this.promptDefault = (await json<{ default: string }>('/zinc/system-prompt').catch(() => ({ default: '' }))).default;
				for (const [k, key] of Object.entries(PROMPT_KEYS)) this.config[key] = s.prompt[k as keyof ZnPrompt];
				if (!s.prompt.text) this.config.zincPrompt = this.promptDefault;
			}
			Object.assign(this.config, {
				[SETTINGS_KEYS.SYSTEM_MESSAGE]: s.instructions ?? '',
				[SETTINGS_KEYS.THEME]: s.theme || this.config[SETTINGS_KEYS.THEME],
				zincThinking: s.thinking ?? 'auto',
				zincToolMode: s.tools?.mode ?? 'auto',
				zincTools: s.tools?.enabled ?? true
			});
			setMode(this.config[SETTINGS_KEYS.THEME] as ColorMode);
			this.save(false);
		} catch {
			// an older zn: local settings only
		}
	}

	private push() {
		if (!this.zn) return;
		const c = this.config;
		const body: ZnSettings = {
			instructions: (c[SETTINGS_KEYS.SYSTEM_MESSAGE] as string) ?? '',
			theme: c[SETTINGS_KEYS.THEME] as string,
			thinking: (c.zincThinking as ZnSettings['thinking']) ?? 'auto',
			tools: { enabled: c.zincTools !== false, mode: (c.zincToolMode as 'auto' | 'manual') ?? 'auto' }
		};
		if (this.promptDefault) {
			// the built-in text, or an empty field, goes as '' (zn's own text, kept current)
			const text = String(c.zincPrompt ?? '').trim();
			const own = text === '' || text === this.promptDefault.trim();
			if (own) c.zincPrompt = this.promptDefault;
			body.prompt = {
				api: c.zincPromptApi === true,
				custom: String(c.zincPersonalityText ?? ''),
				enabled: c.zincPromptOn !== false,
				personality: String(c.zincPersonality ?? 'friendly'),
				text: own ? '' : text,
				verbosity: String(c.zincVerbosity ?? 'balanced')
			};
		}
		void json('/zinc/settings', 'PUT', body).catch((e) => console.error('settings not saved in zn:', e));
	}

	private save(shared: boolean) {
		SettingsService.saveConfig(this.config, []);
		if (shared) this.push();
	}

	getConfig<K extends keyof SettingsConfigType>(key: K): SettingsConfigType[K] {
		return this.config[key];
	}

	updateConfig<K extends keyof SettingsConfigType>(key: K, value: SettingsConfigType[K]): void {
		this.config[key] = value;
		this.save(SHARED.has(key as string));
	}

	updateMultipleConfig(updates: Partial<SettingsConfigType>) {
		Object.assign(this.config, updates);
		this.save(Object.keys(updates).some((k) => SHARED.has(k)));
	}

	updateTheme(theme: string) {
		this.updateConfig(SETTINGS_KEYS.THEME, theme);
		setMode(theme as ColorMode);
	}
}

export const settingsStore = new SettingsStore();
