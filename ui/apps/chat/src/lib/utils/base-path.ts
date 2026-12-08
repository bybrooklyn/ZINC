import { asset } from '$app/paths';
import type { AssetPath } from '$app/types';

export function withBase(path: string): string {
	return asset(path.replace(/^\//, '') as AssetPath);
}
