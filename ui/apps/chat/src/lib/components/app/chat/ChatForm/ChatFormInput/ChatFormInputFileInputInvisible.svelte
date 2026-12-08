<script lang="ts">
	interface Props {
		class?: string;
		/** ZInC: pick a folder (its files go with their paths) */
		directory?: boolean;
		multiple?: boolean;
		onFileSelect?: (files: File[]) => void;
	}

	let { class: className = '', directory = false, multiple = true, onFileSelect }: Props = $props();

	let fileInputElement: HTMLInputElement | undefined;

	export function click() {
		fileInputElement?.click();
	}

	function handleFileSelect(event: Event) {
		const input = event.target as HTMLInputElement;

		if (input.files) {
			onFileSelect?.(Array.from(input.files));
		}

		input.value = '';
	}
</script>

<input
	bind:this={fileInputElement}
	class="hidden {className}"
	{multiple}
	onchange={handleFileSelect}
	type="file"
	webkitdirectory={directory || undefined}
/>
