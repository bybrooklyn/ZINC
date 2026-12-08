<script lang="ts">
	import '../app.css';
	import * as Tooltip from '@ggml-org/llama-ui/ui/tooltip';
	import { GlassKey, MenuIcon, SidebarNavigation, ZincImportOld } from '#lib/components/app/index.ts';
	import {
		BOX_BORDER,
		CHAT_FORM_CHROME_FADE_MS,
		ROUTES,
		TOOLTIP_DELAY_DURATION
	} from '#lib/constants/index.ts';
	import { useKeyboardShortcuts } from '#lib/hooks/use-keyboard-shortcuts.svelte.ts';
	import { useSidebarReveal } from '#lib/hooks/use-sidebar-reveal.svelte.ts';
	import { RouterService } from '#lib/services/router.service.ts';
	import { conversationsStore, deviceStore, settingsStore, uiStore } from '#lib/stores/index.ts';
	import { initStores } from '#lib/stores/init.ts';
	import { hapticTap } from '#lib/utils/index.ts';
	import { goto, syncLinkHistoryMode } from '#lib/utils/navigation.ts';
	import { page } from '$app/state';
	import { mode, ModeWatcher } from 'mode-watcher';
	import { fade } from 'svelte/transition';
	import { Toaster } from 'svelte-sonner';

	let { children } = $props();

	// store startup, ordered explicitly instead of import side effects
	void initStores();

	let innerHeight = $state<number | undefined>();
	let innerWidth = $state(typeof window !== 'undefined' ? window.innerWidth : 0);

	let chatSidebar: { editActiveConversation?: () => void } | undefined = $state();

	function navigateToConversation(direction: -1 | 1) {
		const allConvs = conversationsStore.conversations;

		if (allConvs.length === 0) return;

		const currentId = page.params.id;

		if (!currentId) {
			goto(RouterService.chat(allConvs[direction === 1 ? 0 : allConvs.length - 1].id));

			return;
		}

		const idx = allConvs.findIndex((c) => c.id === currentId);

		if (idx === -1) return;

		const targetIdx = idx + direction;

		if (targetIdx >= 0 && targetIdx < allConvs.length) {
			goto(RouterService.chat(allConvs[targetIdx].id));
		} else {
			conversationsStore.openNewChat();
		}
	}

	// the phone's menu key: opening the sidebar lands with a haptic tap, as a native drawer does
	function toggleSidebar() {
		if (!uiStore.isSidebarExpanded) hapticTap();

		uiStore.isSidebarExpanded = !uiStore.isSidebarExpanded;
	}

	const sidebarReveal = useSidebarReveal();

	const isRevealed = $derived(uiStore.isSidebarExpanded || sidebarReveal.dragOffset !== null);

	// phone only: the page slides aside by the sidebar's width, or follows the finger mid-drag
	const revealTransform = $derived.by(() => {
		if (!deviceStore.isMobile) return undefined;

		if (sidebarReveal.dragOffset !== null)
			return `translate3d(${sidebarReveal.dragOffset}px, 0, 0)`;

		return uiStore.isSidebarExpanded ? 'translateX(var(--sidebar-reveal))' : undefined;
	});

	const { handleKeydown } = useKeyboardShortcuts({
		editActiveConversation: () => chatSidebar?.editActiveConversation?.(),
		navigateToNextConversation: () => navigateToConversation(1),
		navigateToPrevConversation: () => navigateToConversation(-1)
	});

	// an installed app replaces history on link clicks too, see #lib/utils/navigation.ts
	$effect(() => {
		void deviceStore.isStandalone;

		syncLinkHistoryMode();
	});

	// Inject custom CSS at runtime through an attachment on the head style node, which reruns when
	// the setting changes; textContent keeps the value as text, never parsed as HTML
	function customCss(node: HTMLStyleElement) {
		node.textContent = (settingsStore.config.customCss as string | undefined) ?? '';
	}
</script>

<svelte:head>
	{#if settingsStore.config.customCss}
		<style {@attach customCss}></style>
	{/if}

</svelte:head>

<svelte:window bind:innerHeight bind:innerWidth onkeydown={handleKeydown} />

<Tooltip.Provider delayDuration={TOOLTIP_DELAY_DURATION}>
	<!-- clip, not hide: the page slid aside for the phone sidebar must not widen the document,
		 or iOS pans it sideways and leaves it stuck there -->
	<div class="flex flex-col overflow-x-clip md:flex-row">
		<SidebarNavigation />

		<!-- min-w-0 lets the chat column shrink below its content width, so wide
		     code blocks and tables scroll inside their own containers instead of
		     stretching the page into a horizontal scrollbar -->
		<!-- svelte-ignore a11y_no_static_element_interactions -->
		<div
			style:transform={revealTransform}
			class={[
				'min-w-0 flex-1',
				deviceStore.isMobile && 'relative z-10 bg-background',
				// the installed iOS app sizes the locked, slid page to the screen less its status bar,
				// so it reaches down by that much more; locked, it cannot scroll by it
				deviceStore.isMobile &&
					(sidebarReveal.isRevealed ? 'min-h-[calc(100dvh+var(--safe-area-top))]' : 'min-h-dvh'),
				deviceStore.isMobile &&
					sidebarReveal.dragOffset === null &&
					'transition-transform duration-300 ease-sheet',
				// slid aside: nothing inside scrolls or takes a tap, which lands on the page itself and
				// closes the sidebar; forced on every descendant, as the fixed bars opt back into events
				sidebarReveal.isRevealed && 'touch-none [&_*]:pointer-events-none!'
			]}
			onclickcapture={sidebarReveal.handleClickCapture}
			onpointercancel={sidebarReveal.handlePointerUp}
			onpointerdown={sidebarReveal.handlePointerDown}
			onpointermove={sidebarReveal.handlePointerMove}
			onpointerup={sidebarReveal.handlePointerUp}
			ontransitionend={sidebarReveal.handleTransitionEnd}
		>
			<!-- the installed app's status bar sits over the page: what scrolls under it fades out;
			     the expanded chat form keeps clear of the bar itself -->
			{#if deviceStore.isMobile && !uiStore.isComposerExpanded}
				<div
					transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}
					aria-hidden="true"
					class="status-bar-fade sidebar-reveal-pin-top pointer-events-none fixed inset-x-0 top-0 z-20"
				></div>

				{#if deviceStore.isIOSSafari}
					<div
						aria-hidden="true"
						class="status-bar-edge sidebar-reveal-pin-top fixed inset-x-0 top-0 z-20"
					></div>

					<!-- under the chat form, which keeps its taps where the two overlap -->
					<div
						aria-hidden="true"
						class="screen-bottom-edge sidebar-reveal-pin-bottom fixed inset-x-0 bottom-0 z-6"
					></div>
				{/if}

				<!-- over the content, under the chat form (see its wrapper in ChatScreen) -->
				<div
					aria-hidden="true"
					class="screen-bottom-fade sidebar-reveal-pin-bottom pointer-events-none fixed inset-x-0 bottom-0 z-5"
				></div>
			{/if}

			<!-- the phone sidebar sits under the page, so its toggle rides on the page; it steps
			     aside while the expanded chat form covers the screen -->
			{#if deviceStore.isMobile && !uiStore.isComposerExpanded}
				<div transition:fade={{ duration: CHAT_FORM_CHROME_FADE_MS }}>
					<GlassKey
						class="sidebar-reveal-pin-top fixed top-(--corner-control-top) left-4 z-30"
						icon={MenuIcon}
						label={uiStore.isSidebarExpanded ? 'Collapse navigation' : 'Expand navigation'}
						onclick={toggleSidebar}
					/>
				</div>
			{/if}

			{@render children?.()}
		</div>

		<!-- frames the slid page as a rounded card; its corners are masked in the sidebar tint -->
		{#if deviceStore.isMobile}
			<!-- a soft shadow cast on the sidebar beside the slid page, so the two read apart. It lies
			     above the frame below: the frame paints a band of the sidebar's tint around the page
			     to round its corners, which would cut the shadow's inner part off at a hard edge. An
			     outer shadow paints only outside its own rounded shape, so the page stays clear -->
			<div
				style:transform={revealTransform}
				aria-hidden="true"
				class={[
					'pointer-events-none fixed inset-0 z-25 rounded-[2.5rem]',
					'shadow-[-0.5rem_0_2rem_-0.25rem_rgb(0_0_0/0.12)] dark:shadow-[-0.5rem_0_2rem_-0.25rem_rgb(0_0_0/0.45)]',
					sidebarReveal.dragOffset === null &&
						'transition-[transform,opacity] duration-300 ease-sheet',
					isRevealed
						? 'opacity-100'
						: 'opacity-0 [transition-delay:0ms,150ms] [transition-duration:300ms,150ms]'
				]}
			></div>

			<div
				style:transform={revealTransform}
				aria-hidden="true"
				class={[
					'pointer-events-none fixed inset-0 z-20 overflow-hidden',
					sidebarReveal.dragOffset === null &&
						'transition-[transform,opacity] duration-300 ease-sheet',
					// on close the corners hold until the page is nearly home, then fade
					isRevealed
						? 'opacity-100'
						: 'opacity-0 [transition-delay:0ms,150ms] [transition-duration:300ms,150ms]'
				]}
			>
				<div
					class="absolute inset-0 rounded-[2.5rem] shadow-[0_0_0_2.5rem_var(--sidebar-reveal-bg)] {BOX_BORDER}"
				></div>
			</div>
		{/if}
	</div>

	<ModeWatcher />

	<Toaster closeButton richColors theme={mode.current} />

	{#if conversationsStore.offerOldImport}
		<ZincImportOld />
	{/if}
</Tooltip.Provider>
