import { stripMentionLinks } from './mention-badge';
import { NEWLINE } from '#lib/constants/index.ts';

export function getPreviewText(content: string, max = 150): string {
	return content.length > max ? content.slice(0, max) + '...' : content;
}
