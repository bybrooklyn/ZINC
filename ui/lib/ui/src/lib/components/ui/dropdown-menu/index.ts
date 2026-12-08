import Content from './dropdown-menu-content.svelte';
import Item from './dropdown-menu-item.svelte';
import Separator from './dropdown-menu-separator.svelte';
import Trigger from './dropdown-menu-trigger.svelte';
import { DropdownMenu as DropdownMenuPrimitive } from 'bits-ui';
// annotated so svelte-package can name the types in the generated declarations
const Sub: typeof DropdownMenuPrimitive.Sub = DropdownMenuPrimitive.Sub;
const Root: typeof DropdownMenuPrimitive.Root = DropdownMenuPrimitive.Root;
export {
	Content,
	Root as DropdownMenu,
	Content as DropdownMenuContent,
	Item as DropdownMenuItem,
	Separator as DropdownMenuSeparator,
	Sub as DropdownMenuSub,
	Trigger as DropdownMenuTrigger,
	Item,
	Root,
	Separator,
	Sub,
	Trigger
};
