import Close from './dialog-close.svelte';
import Content from './dialog-content.svelte';
import Header from './dialog-header.svelte';
import Overlay from './dialog-overlay.svelte';
import Title from './dialog-title.svelte';
import { Dialog as DialogPrimitive } from 'bits-ui';
const Root = DialogPrimitive.Root;
const Portal = DialogPrimitive.Portal;
export {
	Root,
	Title,
	Portal,
	Header,
	Overlay,
	Content,
	Close,
	//
	Root as Dialog,
	Title as DialogTitle,
	Portal as DialogPortal,
	Header as DialogHeader,
	Overlay as DialogOverlay,
	Content as DialogContent,
	Close as DialogClose
};
