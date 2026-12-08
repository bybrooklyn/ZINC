/**
 * serverStore - whether zn answers: GET /props once at start (and on retry), which the error
 * splash reads, an API key it asks for included. While zn loads its model it answers 503:
 * the store retries every second.
 */
import { HTTP_STATUS } from '#lib/constants/index.ts';
import { ApiError, json } from '#lib/services/zn.service.ts';

const LOADING_RETRY_INTERVAL_MS = 1000;

class ServerStore {
	asksForApiKey = $state<boolean | null>(null);
	error = $state<string | null>(null);
	loading = $state(false);
	status = $state<number | null>(null);
	private retryTimer: ReturnType<typeof setTimeout> | null = null;

	async fetch(): Promise<void> {
		if (this.retryTimer) clearTimeout(this.retryTimer);
		this.retryTimer = null;
		try {
			await json('/props');
			this.error = null;
			this.status = null;
			this.asksForApiKey = false;
		} catch (e) {
			this.error = e instanceof Error ? e.message : String(e);
			this.status = e instanceof ApiError ? e.status : null;
			this.asksForApiKey =
				this.status === HTTP_STATUS.UNAUTHORIZED || this.status === HTTP_STATUS.FORBIDDEN;
			if (this.status === HTTP_STATUS.SERVICE_UNAVAILABLE)
				this.retryTimer = setTimeout(() => void this.fetch(), LOADING_RETRY_INTERVAL_MS);
		}
	}
}

export const serverStore = new ServerStore();
