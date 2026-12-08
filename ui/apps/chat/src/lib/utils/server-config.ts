import { withBase } from './base-path';


/** The file next to index.html that holds the settings a host gives the app. */
export const SERVER_CONFIG_FILE = '/config.json';

let serverBase = '';

export function normalizeServerBase(value: unknown): string {
	if (typeof value !== 'string' || !value.trim()) return '';

	try {
		const url = new URL(value.trim());
		if (url.protocol !== 'http:' && url.protocol !== 'https:') return '';
		return `${url.origin}${url.pathname.replace(/\/+$/, '')}`;
	} catch {
		return '';
	}
}

/** Names the server, as `config.json` does. Empty puts it back on the app's own origin. */
export function setServerBase(value: unknown): void {
	serverBase = normalizeServerBase(value);
}

export async function loadServerConfig(): Promise<void> {
	try {
		const response = await fetch(withBase(SERVER_CONFIG_FILE), { cache: 'no-store' });
		if (!response.ok) return;
		const config: unknown = await response.json();
		if (config && typeof config === 'object' && 'server' in config) setServerBase(config.server);
	} catch {
		// no config.json: the server is the one that serves the app
	}
}

/** The URL of a server path (`/props`, `./props`): on the configured server, else on the app's origin. */
export function serverUrl(path: string): string {
	return serverBase ? `${serverBase}/${path.replace(/^\.?\//, '')}` : withBase(path);
}
