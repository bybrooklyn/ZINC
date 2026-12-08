<script lang="ts">
	import { ChatForm } from '#lib/components/app/index.ts';
	import { useDraftMessages } from '#lib/hooks/use-draft-messages.svelte.ts';
	import { deviceStore } from '#lib/stores/index.ts';
	import type { ChatUploadedFile } from '#lib/types/index.ts';
	import { hapticTap, shouldTypeToFocus } from '#lib/utils/index.ts';
	import { afterNavigate } from '$app/navigation';
	import { page } from '$app/state';
	import { onMount, tick } from 'svelte';

	interface Props {
		class?: string;
		disabled?: boolean;
		isLoading?: boolean;
		onFileRemove?: (fileId: string) => void;
		onFileUpload?: (files: File[]) => void;
		onSend?: (message: string, files?: ChatUploadedFile[]) => Promise<boolean>;
		onStop?: () => void;
		uploadedFiles?: ChatUploadedFile[];
	}

	let {
		class: className,
		disabled = false,
		isLoading = false,
		onFileRemove,
		onFileUpload,
		onSend,
		onStop,
		uploadedFiles = $bindable([])
	}: Props = $props();

	let chatFormRef: ChatForm | undefined = $state(undefined);

	let formWrapperEl: HTMLDivElement | undefined = $state();
	let chatId = $derived(page.params.id as string | undefined);

	$effect(() => {
		if (!formWrapperEl) return;

		const formEl = formWrapperEl.querySelector('form') as HTMLElement | null;

		if (!formEl) return;

		// Every write restyles the whole conversation, so it happens only when the rounded height
		// changes, on the chat screen around the last assistant message that reads it, and in the
		// next frame: written from this observer, the stick-to-bottom's observer reading the page
		// height right after would force that restyle and a layout on the spot
		const heightTarget = formEl.closest<HTMLElement>('.chat-screen') ?? document.documentElement;

		let heightFrame: number | null = null;
		let lastFormHeight = -1;

		const updateHeight = () => {
			heightFrame = null;

			const height = Math.round(formEl.getBoundingClientRect().height);

			if (height === lastFormHeight) return;

			lastFormHeight = height;
			heightTarget.style.setProperty('--chat-form-height', `${height}px`);
		};

		updateHeight();

		const resizeObserver = new ResizeObserver(() => {
			heightFrame ??= requestAnimationFrame(updateHeight);
		});

		resizeObserver.observe(formEl);

		return () => {
			resizeObserver.disconnect();

			if (heightFrame !== null) cancelAnimationFrame(heightFrame);

			heightTarget.style.removeProperty('--chat-form-height');
		};
	});
	let hasLoadingAttachments = $derived(uploadedFiles.some((f) => f.isLoading));
	let message = $state('');
	let previousIsLoading = $derived(isLoading);

	const { clearDraft } = useDraftMessages({
		getChatId: () => chatId,
		getFiles: () => uploadedFiles,
		getMessage: () => message,
		setFiles: (f) => (uploadedFiles = f),
		setMessage: (m) => (message = m)
	});

	function handleFilesAdd(files: File[]) {
		onFileUpload?.(files);
	}

	async function handleSubmit() {
		if ((!message.trim() && uploadedFiles.length === 0) || disabled || hasLoadingAttachments)
			return;

		// the message goes: a phone confirms it by feel. Before any await, so it still runs inside
		// the tap or keypress that sent it, which iOS needs to play the tick
		hapticTap();

		const messageToSend = message.trim();
		const filesToSend = [...uploadedFiles];

		message = '';
		uploadedFiles = [];
		clearDraft();

		// called in the same task: the page still sees the form as it was sent (expanded or not)
		const success = await onSend?.(messageToSend, filesToSend);

		if (!success) {
			message = messageToSend;
			uploadedFiles = filesToSend;
			await tick();
			chatFormRef?.expandForMessage();
		}
	}

	function handleUploadedFileRemove(fileId: string) {
		onFileRemove?.(fileId);
	}

	// Auto-focus must not steal focus already claimed elsewhere (e.g. the system
	// message editor opened just before a navigation)
	function focusFormUnlessCaptured() {
		const active = document.activeElement;

		if (active instanceof HTMLTextAreaElement || active instanceof HTMLInputElement) return;

		chatFormRef?.focus();
	}

	// Typing while nothing takes text starts the message: focused during keydown, the
	// character the key types lands in the form
	function handleWindowKeydown(event: KeyboardEvent) {
		if (disabled || deviceStore.isMobile || !shouldTypeToFocus(event)) return;

		chatFormRef?.focus();
	}

	onMount(() => {
		if (!deviceStore.isMobile) {
			setTimeout(focusFormUnlessCaptured, 100);
		}
	});

	afterNavigate((navigation) => {
		if (navigation?.from != null && !deviceStore.isMobile) {
			setTimeout(focusFormUnlessCaptured, 100);
		}
	});

	$effect(() => {
		if (previousIsLoading && !isLoading) {
			setTimeout(focusFormUnlessCaptured, 10);
		}

		previousIsLoading = isLoading;
	});
</script>

<svelte:window onkeydown={handleWindowKeydown} />

<div bind:this={formWrapperEl} class="chat-screen-form-wrapper">
	<ChatForm
		bind:this={chatFormRef}
		bind:uploadedFiles
		bind:value={message}
		class="mx-auto max-w-3xl {className}"
		{disabled}
		expandable
		{isLoading}
		onFilesAdd={handleFilesAdd}
		{onStop}
		onSubmit={handleSubmit}
		onUploadedFileRemove={handleUploadedFileRemove}
	/>
</div>
