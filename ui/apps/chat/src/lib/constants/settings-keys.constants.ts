/** The keys of the settings kept in localStorage (LlamaUi.config), as upstream named them. */
export const SETTINGS_KEYS = {
	ALWAYS_SHOW_MESSAGE_STATS: 'alwaysShowMessageStats',
	API_KEY: 'apiKey',
	CUSTOM_CSS: 'customCss',
	DISABLE_AUTO_SCROLL: 'disableAutoScroll',
	FULL_HEIGHT_BLOCKS: 'fullHeightBlocks',
	/** ZInC: a browser notification when a long reply ends in a hidden tab */
	NOTIFY: 'zincNotify',
	PASTE_LONG_TEXT_TO_FILE_LEN: 'pasteLongTextToFileLen',
	RENDER_THINKING_AS_MARKDOWN: 'renderThinkingAsMarkdown',
	RENDER_USER_CONTENT_AS_MARKDOWN: 'renderUserContentAsMarkdown',
	/** ZInC: rich answers (tables, charts, cards, steps, buttons from zinc-ui blocks), opt-in */
	RICH: 'zincRich',
	SEND_ON_ENTER: 'sendOnEnter',
	SHOW_MESSAGE_STATS: 'showMessageStats',
	SHOW_WORK_IN_PROGRESS: 'showWorkInProgress',
	SYSTEM_MESSAGE: 'systemMessage',
	THEME: 'theme'
} as const;
