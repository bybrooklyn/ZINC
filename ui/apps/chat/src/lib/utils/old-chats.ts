// ZInC: chats the old UI kept in this browser's IndexedDB (Dexie DB "LlamaUi", before that
// "LlamacppWebui"). Read only; each is exported in upstream's {conv, messages} shape.
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/index.ts';
export interface OldChat {
	conv: DatabaseConversation;
	messages: DatabaseMessage[];
}

export const OLD_ASKED = 'zinc.oldChatsAsked';
const NAMES = ['LlamaUi', 'LlamacppWebui'];

function all<T>(db: IDBDatabase, store: string): Promise<T[]> {
	return new Promise((ok) => {
		if (!db.objectStoreNames.contains(store)) return ok([]);
		const r = db.transaction(store).objectStore(store).getAll();
		r.onsuccess = () => ok(r.result as T[]);
		r.onerror = () => ok([]);
	});
}

function open(name: string): Promise<IDBDatabase | null> {
	return new Promise((ok) => {
		const r = indexedDB.open(name);
		// it did not exist: leave no empty one behind
		r.onupgradeneeded = () => r.transaction?.abort();
		r.onsuccess = () => ok(r.result);
		r.onerror = () => ok(null);
	});
}

export async function readOldChats(): Promise<OldChat[]> {
	if (typeof indexedDB === 'undefined' || !indexedDB.databases) return [];
	const have = new Set((await indexedDB.databases().catch(() => [])).map((d) => d.name));
	const out = new Map<string, OldChat>();
	for (const name of NAMES.filter((n) => have.has(n))) {
		const db = await open(name);
		if (!db) continue;
		const convs = await all<DatabaseConversation>(db, 'conversations');
		const msgs = await all<DatabaseMessage>(db, 'messages');
		db.close();
		for (const c of convs)
			if (!out.has(c.id)) out.set(c.id, { conv: c, messages: msgs.filter((m) => m.convId === c.id) });
	}
	return [...out.values()].sort((a, b) => b.conv.lastModified - a.conv.lastModified);
}

/** the branch the old UI showed (currNode up to the root), for viewing without the API */
export function linearOld({ conv, messages }: OldChat): OldChat {
	const byId = new Map(messages.map((m) => [m.id, m]));
	const path: DatabaseMessage[] = [];
	for (let m = byId.get(conv.currNode ?? ''); m && path.length < 10000; m = byId.get(m.parent ?? ''))
		if ((m.role === 'user' || m.role === 'assistant') && (m.content || m.reasoningContent)) path.push(m);
	return { conv, messages: path.reverse() };
}
