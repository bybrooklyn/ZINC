<script lang="ts">
	import { CollapsibleContentBlock, MarkdownContent } from '#lib/components/app/index.ts';
	import { REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX, SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { AgenticSectionType } from '#lib/enums/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import type { AgenticSection, DatabaseMessageExtra } from '#lib/types/index.ts';

	interface Props {
		section: AgenticSection;
		open: boolean;
		isStreaming: boolean;
		hasReasoningError?: boolean;
		attachments?: DatabaseMessageExtra[];
		onToggle?: () => void;
	}

	let {
		attachments,
		hasReasoningError = false,
		isStreaming,
		onToggle,
		open,
		section
	}: Props = $props();

	const fullHeightBlocks = $derived(
		Boolean(settingsStore.config[SETTINGS_KEYS.FULL_HEIGHT_BLOCKS])
	);

	const currentConfig = settingsStore.config;

	const REASONING_HEADER = 'Reasoning';
	const REASONING_HEADER_PENDING = 'Reasoning...';
	const REASONING_SUBTITLE_ERROR = 'Error';
	const REASONING_SUBTITLE_CANCELLED = 'Cancelled';

	const isPending = $derived(section.type === AgenticSectionType.REASONING_PENDING);
	const title = $derived(isPending && isStreaming ? REASONING_HEADER_PENDING : REASONING_HEADER);
	const subtitle = $derived.by(() => {
		if (isPending && !isStreaming) {
			return hasReasoningError ? REASONING_SUBTITLE_ERROR : REASONING_SUBTITLE_CANCELLED;
		}

		if (section.wasInterrupted) {
			return hasReasoningError ? REASONING_SUBTITLE_ERROR : REASONING_SUBTITLE_CANCELLED;
		}

		return isStreaming ? '' : undefined;
	});
	const shimmerTitle = $derived(isPending && isStreaming);

	// ZInC: the last lines of the reasoning under the closed header, live while it streams.
	// Only the tail is looked at, so a long trace costs the same per token as a short one.
	const PREVIEW_LINES = 3;
	const PREVIEW_TAIL_CHARS = 600;
	const preview = $derived.by(() => {
		if (open || !section.content) return '';
		const tail = section.content.slice(-PREVIEW_TAIL_CHARS);
		const lines = tail.split('\n').filter((l) => l.trim() !== '');
		return lines.slice(-PREVIEW_LINES).join('\n');
	});

	let scrollEl: HTMLDivElement | undefined = $state();

	const SCROLL_BOTTOM_THRESHOLD_PX = REASONING_SCROLL_AT_BOTTOM_THRESHOLD_PX;

	let userScrolledUp = $state(false);
	let lastScrollTop = 0;
	let pendingFrame: number | null = null;

	function isAtBottom(): boolean {
		if (!scrollEl) return false;

		return (
			scrollEl.scrollHeight - scrollEl.clientHeight - scrollEl.scrollTop <=
			SCROLL_BOTTOM_THRESHOLD_PX
		);
	}

	function scrollToBottomOnFrame() {
		if (pendingFrame !== null || !scrollEl || userScrolledUp) return;

		pendingFrame = requestAnimationFrame(() => {
			pendingFrame = null;

			// User may scroll between scheduling and paint.
			if (scrollEl && !userScrolledUp) {
				scrollEl.scrollTop = scrollEl.scrollHeight;
			}
		});
	}

	function handleScrollEvent() {
		if (!scrollEl) return;

		const isScrollingUp = scrollEl.scrollTop < lastScrollTop;

		if (isScrollingUp && !isAtBottom()) {
			userScrolledUp = true;
		} else if (isAtBottom()) {
			userScrolledUp = false;
		}

		lastScrollTop = scrollEl.scrollTop;
	}

	$effect(() => {
		void section.content;

		if (!scrollEl || !isPending || !isStreaming) return;

		scrollToBottomOnFrame();
	});

	$effect(() => {
		// Layout shifts that don't change section.content (markdown re-parse,
		// syntax-highlight settle, image loads).
		if (!scrollEl || !isPending || !isStreaming) return;

		const observer = new MutationObserver(() => scrollToBottomOnFrame());

		observer.observe(scrollEl, {
			characterData: true,
			childList: true,
			subtree: true
		});

		return () => observer.disconnect();
	});

	$effect(() => {
		// Pin to bottom at the start of each round.
		if (!isPending) {
			userScrolledUp = false;
			lastScrollTop = 0;
		}
	});
</script>

<CollapsibleContentBlock
	class="my-2"
	{onToggle}
	{open}
	pinnedChevron
	{shimmerTitle}
	{subtitle}
	{title}
>
	<div
		bind:this={scrollEl}
		class={['reasoning-content', !fullHeightBlocks && 'is-clamped']}
		onscroll={handleScrollEvent}
	>
		{#if currentConfig.renderThinkingAsMarkdown}
			<MarkdownContent {attachments} class="text-muted-foreground" content={section.content} />
		{:else}
			<div
				class="text-body-sm leading-relaxed wrap-break-word whitespace-pre-wrap text-muted-foreground"
			>
				{section.content}
			</div>
		{/if}
	</div>
</CollapsibleContentBlock>

{#if preview}
	<!-- ZInC: click opens the full trace, as the header does -->
	<button
		class={[
			'reasoning-preview -mt-1 mb-2 block w-full cursor-pointer border-l border-muted-foreground/25 pl-3 text-left text-caption leading-snug wrap-break-word whitespace-pre-wrap text-muted-foreground/70',
			// one short line needs no fade
			(preview.includes('\n') || preview.length > 80) && 'is-faded'
		]}
		data-slot="zinc-reasoning-preview"
		onclick={onToggle}
		type="button"
	>
		{preview}
	</button>
{/if}

<style>
	.reasoning-preview {
		/* the newest lines at the bottom, the oldest fading out at the top */
		display: flex;
		flex-direction: column;
		justify-content: flex-end;
		max-height: calc(3lh + 0.25rem);
		overflow: hidden;
	}

	.reasoning-preview.is-faded {
		mask-image: linear-gradient(to bottom, transparent, black 45%);
	}

	.reasoning-content.is-clamped {
		/* page zoom shrinks the viewport, keep the box inside it */
		max-height: min(28rem, 50dvh);
		overflow-y: auto;
		scrollbar-gutter: stable;
		padding-right: 0.25rem;
	}
</style>
