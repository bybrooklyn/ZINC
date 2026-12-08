import Content from './context-menu-content.svelte';
import Item from './context-menu-item.svelte';
import Separator from './context-menu-separator.svelte';
import Trigger from './context-menu-trigger.svelte';
import { ContextMenu as ContextMenuPrimitive } from 'bits-ui';
const Sub = ContextMenuPrimitive.Sub;
const Root = ContextMenuPrimitive.Root;
export {
	Content,
	Root as ContextMenu,
	Content as ContextMenuContent,
	Item as ContextMenuItem,
	Separator as ContextMenuSeparator,
	Sub as ContextMenuSub,
	Trigger as ContextMenuTrigger,
	Item,
	Root,
	Separator,
	Sub,
	Trigger
};
