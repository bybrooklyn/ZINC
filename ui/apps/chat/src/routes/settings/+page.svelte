<script lang="ts">
	import { SettingsChat } from '#lib/components/app/settings/index.ts';
	import { APP_NAME } from '#lib/constants/index.ts';
</script>

<svelte:head>
	<title>Settings - {APP_NAME}</title>
</svelte:head>

<div
	class="[--settings-tabs-top:calc(var(--corner-control-top)+3rem)] flex w-full flex-col pt-(--page-top) max-md:pb-safe-4 md:pt-6"
>
	<div class="flex min-w-0 flex-col gap-1 px-4 pb-2 md:px-8">
		<h1 class="text-heading tracking-tight">Settings</h1>

		<p class="text-body-sm text-muted-foreground">
			How the app looks, chats and talks to the server.
		</p>
	</div>

	<SettingsChat
		mobileHeaderClass="top-(--settings-tabs-top) z-25 data-stuck:before:absolute data-stuck:before:inset-x-0 data-stuck:before:bottom-full data-stuck:before:h-(--settings-tabs-top) data-stuck:before:bg-background"
	/>
</div>
