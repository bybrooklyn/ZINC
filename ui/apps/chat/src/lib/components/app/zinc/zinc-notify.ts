// ZInC: a browser notification when a reply that took over 10 s finishes while the tab
// is hidden. Opt-in (settings key zincNotify, set in the model settings dialog).
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
// direct, not via the barrel: the chat store imports this
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';

const MIN_MS = 10_000;
const supported = () => typeof window !== 'undefined' && 'Notification' in window;

/** From a user gesture (the toggle): whether notifications may be shown. */
export async function allowNotifications(): Promise<boolean> {
	if (!supported()) return false;

	if (Notification.permission === 'default') await Notification.requestPermission();

	return Notification.permission === 'granted';
}

/** When a reply's request goes out. */
export function replyStarted(): number {
	return performance.now();
}

/** When it is done: notify if it took long, the tab is hidden and the user opted in. */
export function replyDone(started: number, tokens?: number): void {
	if (!settingsStore.config[SETTINGS_KEYS.NOTIFY] || !supported()) return;

	const ms = performance.now() - started;

	if (!document.hidden || ms <= MIN_MS || Notification.permission !== 'granted') return;

	const n = tokens ? `${tokens} tokens in ` : '';

	new Notification('Reply ready', { body: `${n}${(ms / 1000).toFixed(0)} s`, tag: 'zinc-reply' });
}
