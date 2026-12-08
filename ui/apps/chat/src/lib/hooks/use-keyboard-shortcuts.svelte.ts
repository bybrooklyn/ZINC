import { KeyboardKey } from '#lib/enums/index.ts';
import { conversationsStore } from '#lib/stores/index.ts';

interface KeyboardShortcutsCallbacks {
	editActiveConversation?: () => void;
	deleteActiveConversation?: () => void;
	navigateToPrevConversation?: () => void;
	navigateToNextConversation?: () => void;
	openSearch?: () => void;
	openSettings?: () => void;
	toggleSidebar?: () => void;
}

export function useKeyboardShortcuts(callbacks: KeyboardShortcutsCallbacks) {
	function handleKeydown(event: KeyboardEvent) {
		const isCmdOrCtrl = event.metaKey || event.ctrlKey;
		const key = event.key.toLowerCase();
		const run = (f?: () => void) => {
			event.preventDefault();
			f?.();
		};

		if (isCmdOrCtrl && event.key === KeyboardKey.K_LOWER) run(callbacks.openSearch);
		else if (isCmdOrCtrl && event.key === KeyboardKey.COMMA) run(callbacks.openSettings);
		else if (isCmdOrCtrl && event.key === KeyboardKey.B_LOWER) run(callbacks.toggleSidebar);
		else if (isCmdOrCtrl && event.shiftKey && key === 'o') run(() => void conversationsStore.openNewChat());
		else if (isCmdOrCtrl && event.shiftKey && event.key === KeyboardKey.E_UPPER) run(callbacks.editActiveConversation);
		else if (isCmdOrCtrl && event.shiftKey && key === 'd') run(callbacks.deleteActiveConversation);
		else if (isCmdOrCtrl && event.shiftKey && event.key === KeyboardKey.ARROW_UP) run(callbacks.navigateToPrevConversation);
		else if (isCmdOrCtrl && event.shiftKey && event.key === KeyboardKey.ARROW_DOWN) run(callbacks.navigateToNextConversation);
	}

	return { handleKeydown };
}
