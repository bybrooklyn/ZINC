import { conversationsStore } from './conversations/index.svelte';
import { serverStore } from './llama-server.svelte';
import { settingsStore } from './settings/index.svelte';
import { validateApiKey } from '#lib/utils/api-key-validation.ts';
import { browser } from '$app/env';

let startup: Promise<void> | null = null;

/** store startup, ordered explicitly instead of import side effects */
export function initStores(): Promise<void> {
	if (!browser) return Promise.resolve();
	startup ??= (async () => {
		settingsStore.initialize();
		void serverStore.fetch();
		void conversationsStore.initialize();
	})();
	return startup;
}

export async function loadAppRoute(fetch: typeof globalThis.fetch): Promise<void> {
	await initStores();
	await validateApiKey(fetch);
}
