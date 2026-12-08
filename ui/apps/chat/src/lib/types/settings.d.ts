import type { ChatMessagePromptProgress, ChatMessageTimings } from './chat';
import type { DatabaseMessageExtra } from './database';
import type { OpenAIToolDefinition } from './mcp';
import type { Icon } from '@lucide/svelte';
import type { SETTING_CONFIG_DEFAULT, SETTINGS_SECTION_TITLES } from '#lib/constants/index.ts';
import type {
	ParameterSource,
	ReasoningEffort,
	SettingsFieldType,
	SettingsPlatform,
	StreamConnectionState,
	SyncableParameterType
} from '#lib/enums/index.ts';
import type { Component } from 'svelte';

export type SettingsConfigValue = string | number | boolean | undefined;

/** Section title type derived from registry section titles. */
export type SettingsSectionTitle =
	(typeof SETTINGS_SECTION_TITLES)[keyof typeof SETTINGS_SECTION_TITLES];

export interface SettingsFieldConfig {
	key: string;
	label: string;
	type: SettingsFieldType;
	isExperimental?: boolean;
	isEssential?: boolean;
	isPositiveInteger?: boolean;
	isPrivate?: boolean;
	placeholder?: string;
	min?: number;
	max?: number;
	dependsOn?: string;
	/** Read-only while this other checkbox setting is on. */
	lockedBy?: string;
	platform?: SettingsPlatform;
	help?: string;
	/** The longer explanation, in a tooltip beside the title. */
	details?: string;
	options?: Array<{ value: string; label: string; icon?: import('svelte').Component<{ class?: string }> }>;
	/** Options rendered for RADIO fields. Each entry maps a `value` (the radio's selected value) to the underlying config `key` whose boolean state mirrors it. */
	radioOptions?: Array<{ value: string; label: string; key: string; isExperimental?: boolean }>;
}

/** Where to open the settings: a section, and the setting in it to bring into view. */
export interface SettingsTarget {
	key?: string;
	slug: string;
}

/** Re-exported for backward compatibility. */
export interface SettingsSection {
	fields?: SettingsFieldConfig[];
	icon: Component;
	slug: string;
	title: SettingsSectionTitle;
}

export type SettingsConfigType = typeof SETTING_CONFIG_DEFAULT & {
	[key: string]: SettingsConfigValue;
};
