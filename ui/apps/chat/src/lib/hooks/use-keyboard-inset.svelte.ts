export function useKeyboardInset(active: () => boolean) {
	$effect(() => {
		const viewport = window.visualViewport;
		if (!active() || !viewport) return;
		const root = document.documentElement;
		const update = () => {
			const inset =
				viewport.scale > 1 ? 0 : window.innerHeight - viewport.height - viewport.offsetTop;
			if (inset > 0) {
				root.style.setProperty('--keyboard-inset', `${Math.round(inset)}px`);
			} else {
				root.style.removeProperty('--keyboard-inset');
			}
		};
		update();
		viewport.addEventListener('resize', update);
		viewport.addEventListener('scroll', update);
		return () => {
			viewport.removeEventListener('resize', update);
			viewport.removeEventListener('scroll', update);
			root.style.removeProperty('--keyboard-inset');
		};
	});
}
