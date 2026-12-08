import { abbreviateHome, lastPathSegment } from './path-display';
import {
	DIRECTORY_PATH_SUFFIX,
	FILE_URI_PREFIX,
	MENTION_BADGE_FILE_ICON_PATHS,
	MENTION_BADGE_FOLDER_ICON_PATHS,
	MENTION_LINK_SCAN_FLAGS
} from '#lib/constants/index.ts';
import { FileMentionEntryType } from '#lib/enums/index.ts';
import type { FileMentionEntry } from '#lib/types/index.ts';

export {
	MENTION_BADGE_CLASSNAME,
	MENTION_BADGE_ICON_CLASSNAME,
	MENTION_BADGE_SVG_ATTRIBUTES,
	MENTION_BADGE_FILE_ICON_PATHS,
	MENTION_BADGE_FOLDER_ICON_PATHS
} from '#lib/constants/index.ts';

// `)` is allowed in a path only when not followed by whitespace or `[`,
// so macOS paths parse while adjacent badges still terminate the match.
const FILE_MENTION_LINK_SOURCE = String.raw`\[([^\]\n]+?)\]\(file:\/\/((?:[^)\n]|\)(?![\s[]))+)\)`;

export function fileMentionLinkRe(flags = ''): RegExp {
	return new RegExp(FILE_MENTION_LINK_SOURCE, flags);
}

/**
 * Collapse every `[name](file://path)` mention to its `name`, dropping the
 * path. Used where a mention must read as plain text (a conversation title)
 * rather than render as a badge.
 */
export function stripMentionLinks(value: string): string {
	return value.replace(fileMentionLinkRe(MENTION_LINK_SCAN_FLAGS), (_match, name: string) => name);
}
