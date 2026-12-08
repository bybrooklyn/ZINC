/**
 * settingsStore - the app's settings, in localStorage; ZInC: instructions, thinking, tools
 * and theme are also zn's (GET/PUT /zinc/settings, docs/29), so every client shares them.
 */

import { SETTING_CONFIG_DEFAULT, SETTINGS_KEYS } from '#lib/constants/index.ts';
import { ColorMode } from '#lib/enums/index.ts';
import { SettingsService } from '#lib/services/settings.service.ts';
import { json } from '#lib/services/zn.service.ts';
import { deviceStore } from '#lib/stores/device.svelte.ts';
import { browser } from '$app/env';
import { setMode } from 'mode-watcher';

interface ZnSettings {
	instructions: string;
	thinking: 'off' | 'low' | 'high' | 'xhigh';
	tools: { enabled: boolean; mode: 'auto' | 'manual' };
	theme: string;
}
/** the keys zn keeps */
const SHARED = new Set<string>([SETTINGS_KEYS.SYSTEM_MESSAGE, SETTINGS_KEYS.THEME, 'zincThinking', 'zincTools', 'zincToolMode']);

class SettingsStore {
	config = $state<SettingsConfigType>({ ...SETTING_CONFIG_DEFAULT });
	isInitialized = $state(false);
	private zn = false;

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
			Object.assign(this.config, {
				[SETTINGS_KEYS.SYSTEM_MESSAGE]: s.instructions ?? '',
				[SETTINGS_KEYS.THEME]: s.theme || this.config[SETTINGS_KEYS.THEME],
				zincThinking: s.thinking ?? 'high',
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
			thinking: (c.zincThinking as ZnSettings['thinking']) ?? 'high',
			tools: { enabled: c.zincTools !== false, mode: (c.zincToolMode as 'auto' | 'manual') ?? 'auto' }
		};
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
