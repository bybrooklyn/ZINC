<script lang="ts">
	// ZInC: chats live in zn: an exported chat (ours or upstream's) imports into it, and each chat
	// exports from its menu in the sidebar.
	import SettingsChatImportExportSection from './SettingsChatImportExportSection.svelte';
	import { Download, Upload } from '@lucide/svelte';
	import { importConversationFile } from '#lib/utils/index.ts';
	import { fade } from 'svelte/transition';
	import { toast } from 'svelte-sonner';
</script>

<div in:fade={{ duration: 150 }} class="space-y-10">
	<SettingsChatImportExportSection
		buttonText="Import a chat"
		description="A chat exported from this app, or from the llama.cpp chat app, as JSON."
		IconComponent={Upload}
		onclick={importConversationFile}
		title="Import"
	/>

	<SettingsChatImportExportSection
		buttonText="How to export"
		description="Each chat exports from its menu in the sidebar, as JSON or Markdown."
		IconComponent={Download}
		onclick={() => toast.info('Open a chat’s menu in the sidebar and pick Export.')}
		title="Export"
	/>
</div>
