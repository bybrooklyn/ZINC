
import { ROUTES } from '#lib/constants/index.ts';
import { resolve } from '$app/paths';
import type { ResolvedPathname } from '$app/types';

export class RouterService {
	static chat(id: string): ResolvedPathname {
		return resolve(ROUTES.CHAT, { id });
	}
}
