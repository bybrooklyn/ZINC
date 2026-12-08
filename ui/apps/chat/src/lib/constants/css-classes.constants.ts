export {
	BOX_BORDER,
	FILTER_TOGGLE_ITEM_CLASS,
	FILTER_TRIGGER_CLASS,
	ICON_CLASS_DEFAULT,
	INPUT_CLASSES,
	PANEL_CLOSE_MOBILE_CLASS
} from '#lib/llama-ui/constants/index.ts';

/** A round matte glass key (see GlassKey): white glass over the page, a faint hairline, and
 *  matte-key's blur and saturation with its small shadow, so what scrolls under it softens. */
export const GLASS_KEY_CLASS =
	'matte-key flex shrink-0 cursor-pointer items-center justify-center rounded-full border border-border/20 bg-(--surface-glass) text-accent-foreground outline-none transition-colors focus-visible:ring-3 focus-visible:ring-ring/50 disabled:pointer-events-none disabled:opacity-50';

/** Small Tailwind size class for inline icons. */
export const ICON_CLASS_SM = 'size-icon-sm';

/** Extra-small Tailwind size class for inline icons. */
export const ICON_CLASS_XS = 'size-icon-xs';

/** A text control in the chat form (upstream's tool permission mode). */
export const CHAT_FORM_CONTROL_TEXT_CLASS = 'h-6 py-0 text-body-sm font-normal';
