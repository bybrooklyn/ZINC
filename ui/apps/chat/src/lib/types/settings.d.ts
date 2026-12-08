import type { SETTING_CONFIG_DEFAULT, SETTINGS_SECTION_TITLES } from '#lib/constants/index.ts';
import type { SettingsFieldType } from '#lib/enums/index.ts';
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
	help?: string;
	/** The longer explanation, in a tooltip beside the title. */
	details?: string;
	options?: Array<{ value: string; label: string; icon?: import('svelte').Component<{ class?: string }> }>;
}

/** Where to open the settings: a section, and the setting in it to bring into view. */
export interface SettingsTarget {
	key?: string;
	slug: string;
}

export interface SettingsSection {
	fields?: SettingsFieldConfig[];
	icon: Component;
	slug: string;
	title: SettingsSectionTitle;
}

export type SettingsConfigType = typeof SETTING_CONFIG_DEFAULT & {
	[key: string]: SettingsConfigValue;
};
