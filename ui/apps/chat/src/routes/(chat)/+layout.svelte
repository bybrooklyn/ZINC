<script lang="ts">
	import { ChatScreen, ZincSetupWizard, ZincToolbar } from '#lib/components/app/index.ts';
	import { page } from '$app/state';

	let { children } = $props();

	let showCenteredEmpty = $derived(!page.params.id);
</script>

<ChatScreen {showCenteredEmpty} />

<!-- ZInC: stats panel and model settings; first-run setup over the chat -->
<ZincToolbar />
<ZincSetupWizard />

{@render children?.()}
