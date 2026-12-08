export const SVG = {
	// CSS classes applied to the inline svg block and its chrome.
	BLOCK_CLASS: 'svg-block',
	DIALOG_SHADOW_STYLE:
		':host{display:inline-block}svg{min-height:min(50vh,12rem);min-width:min(80vw,20rem);max-width:none;max-height:none;height:auto;width:auto;display:block}',
	ID_ATTR: 'data-svg-id',

	INLINE_SHADOW_STYLE:
		':host{display:block;width:100%;text-align:center}svg{box-sizing:border-box;display:block;margin:0 auto;width:auto;height:auto;max-width:100%;max-height:min(70vh,calc(var(--max-message-height,70vh) - 4rem));min-height:8rem;padding:3rem 1rem}',
	// Languages that mark a code block as svg content.
	LANGUAGE: 'svg',
	MAX_BYTES: 256 * 1024,

	RENDERED_ATTR: 'data-svg-rendered',
	SANITIZE_CONFIG: {
		ADD_ATTR: ['calcMode', 'from', 'to'],
		ADD_TAGS: ['animate', 'set', 'use'],
		FORBID_TAGS: ['foreignObject', 'script'],
		USE_PROFILES: { svg: true, svgFilters: true }
	},
	SCROLL_CONTAINER_CLASS: 'svg-scroll-container',

	// data-attributes used to stash per-block svg state on the DOM node.
	SOURCE_ATTR: 'data-svg-source',

	TAG_PREFIX: '<svg',

	WRAPPER_CLASS: 'svg-block-wrapper',

	XML_LANGUAGE: 'xml'
};
