

interface UseChatScreenDragAndDropOptions {
	/** Called when the user drops files and no message is being edited. */
	onDrop: (files: File[]) => void;
}

export function useChatScreenDragAndDrop(options: UseChatScreenDragAndDropOptions) {
	let dragCounter = $state(0);
	let isDragOver = $state(false);

	function handleDragEnter(event: DragEvent) {
		event.preventDefault();
		event.stopPropagation();
		dragCounter++;
		if (event.dataTransfer?.types.includes('Files')) {
			isDragOver = true;
		}
	}

	function handleDragLeave(event: DragEvent) {
		event.preventDefault();
		event.stopPropagation();
		dragCounter--;
		if (dragCounter === 0) {
			isDragOver = false;
		}
	}

	function handleDragOver(event: DragEvent) {
		event.preventDefault();
		event.stopPropagation();
	}

	async function handleDrop(event: DragEvent) {
		event.preventDefault();
		event.stopPropagation();
		isDragOver = false;
		dragCounter = 0;
		if (!event.dataTransfer?.files) return;
		const files = Array.from(event.dataTransfer.files);
		if (files.length === 0) return;
		options.onDrop(files);
	}

	return {
		dragHandlers: {
			dragenter: handleDragEnter,
			dragleave: handleDragLeave,
			dragover: handleDragOver,
			drop: handleDrop
		},
		get isDragOver() {
			return isDragOver;
		}
	};
}
