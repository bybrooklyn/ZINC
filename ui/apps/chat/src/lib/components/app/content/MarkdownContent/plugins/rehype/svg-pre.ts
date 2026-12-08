import { createPreTransform } from './pre-transform';
import { SVG } from '#lib/constants/index.ts';

export const rehypeSvgPre = createPreTransform(
	[SVG.LANGUAGE, SVG.XML_LANGUAGE],
	SVG.BLOCK_CLASS,
	(text) => text.startsWith(SVG.TAG_PREFIX)
);
