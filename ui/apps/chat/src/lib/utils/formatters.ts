import {
	MEDIUM_DURATION_THRESHOLD,
	MS_PER_SECOND,
	RELATIVE_TIME_MAX_DAYS,
	SECONDS_PER_DAY,
	SECONDS_PER_HOUR,
	SECONDS_PER_MINUTE,
	SHORT_DURATION_THRESHOLD
} from '#lib/constants/index.ts';

/**
 * Formats file size in bytes to human readable format
 * Supports Bytes, KB, MB, and GB
 *
 * @param bytes - File size in bytes (or unknown for safety)
 * @returns Formatted file size string
 */
export function formatFileSize(bytes: number | unknown): string {
	if (typeof bytes !== 'number') return 'Unknown';

	if (bytes === 0) return '0 Bytes';

	const k = 1024;
	const sizes = ['Bytes', 'KB', 'MB', 'GB'];
	const i = Math.floor(Math.log(bytes) / Math.log(k));

	return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
}

/** Separator between the context values shown for one model, e.g. `8192 / 4096`. */
const CONTEXT_VALUE_SEPARATOR = ' / ';
/** Unit the context values are shown in. */
const CONTEXT_UNIT = 'tokens';
/** Shown where a value is unknown. */
const UNKNOWN_VALUE = '-';

/**
 * Formats a past timestamp as a coarse relative label.
 * Examples: "just now", "37 minutes ago", "1 hour ago", "3 days ago"
 *
 * @param timestamp - Epoch milliseconds in the past
 * @returns Relative time string
 */
export function formatRelativeTime(timestamp: number): string {
	const elapsedSeconds = (Date.now() - timestamp) / MS_PER_SECOND;
	const plural = (value: number, unit: string) => `${value} ${unit}${value === 1 ? '' : 's'} ago`;

	if (elapsedSeconds < SECONDS_PER_MINUTE) return 'just now';

	if (elapsedSeconds < SECONDS_PER_HOUR) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_MINUTE), 'minute');
	}

	if (elapsedSeconds < SECONDS_PER_DAY) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_HOUR), 'hour');
	}

	if (elapsedSeconds < RELATIVE_TIME_MAX_DAYS * SECONDS_PER_DAY) {
		return plural(Math.floor(elapsedSeconds / SECONDS_PER_DAY), 'day');
	}

	return new Date(timestamp).toLocaleDateString();
}

function pad2(value: number): string {
	return String(value).padStart(2, '0');
}

/**
 * Formats milliseconds to a human-readable time string for performance metrics.
 * Examples: "4h 12min 54s", "12min 34s", "45s", "0.5s"
 *
 * @param ms - Time in milliseconds
 * @returns Formatted time string
 */
export function formatPerformanceTime(ms: number): string {
	if (ms < 0) return '0s';

	const totalSeconds = ms / MS_PER_SECOND;

	if (totalSeconds < SHORT_DURATION_THRESHOLD) {
		return `${totalSeconds.toFixed(1)}s`;
	}

	if (totalSeconds < MEDIUM_DURATION_THRESHOLD) {
		return `${totalSeconds.toFixed(1)}s`;
	}

	const hours = Math.floor(totalSeconds / SECONDS_PER_HOUR);
	const minutes = Math.floor((totalSeconds % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE);
	const seconds = Math.floor(totalSeconds % SECONDS_PER_MINUTE);
	const parts: string[] = [];

	if (hours > 0) {
		parts.push(`${hours}h`);
	}

	if (minutes > 0) {
		parts.push(`${minutes}min`);
	}

	if (seconds > 0 || parts.length === 0) {
		parts.push(`${seconds}s`);
	}

	return parts.join(' ');
}

/**
 * A running time that ticks once a second: whole seconds under a minute, so
 * the label does not flicker every tick, then as formatPerformanceTime.
 */
export function formatElapsedTime(ms: number): string {
	const elapsedMs = Math.max(0, ms);

	return elapsedMs < SECONDS_PER_MINUTE * MS_PER_SECOND
		? `${Math.floor(elapsedMs / MS_PER_SECOND)}s`
		: formatPerformanceTime(elapsedMs);
}
