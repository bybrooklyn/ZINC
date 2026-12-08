<script lang="ts">
	// ZInC: "Notify when a reply is ready" (key zincNotify). Turning it on asks the browser; a
	// refusal turns it back off. Browsers allow it only over HTTPS or on localhost.
	import { Label } from '#lib/llama-ui/components/ui/label/index.ts';
	import { Switch } from '#lib/llama-ui/components/ui/switch/index.ts';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { settingsStore } from '#lib/stores/index.ts';
	import { allowNotifications } from './zinc-notify.ts';

	const supported = typeof window !== 'undefined' && 'Notification' in window;
	let refused = $state(false);

	async function change(on: boolean) {
		refused = false;
		if (on && !(await allowNotifications())) {
			refused = true;
			on = false;
		}
		settingsStore.updateConfig(SETTINGS_KEYS.NOTIFY, on);
	}
</script>

<div class="flex items-center justify-between gap-12">
	<div class="grid gap-1.5">
		<Label class="text-label" for="zinc-notify">Notify when a reply is ready</Label>

		<p class="text-caption text-muted-foreground">
			{!supported
				? 'Browsers allow notifications only over HTTPS or on localhost.'
				: refused
					? 'The browser refused notifications for this page.'
					: 'When a reply that took over 10 s finishes while this tab is hidden.'}
		</p>
	</div>

	<Switch
		checked={settingsStore.config[SETTINGS_KEYS.NOTIFY] === true}
		disabled={!supported}
		id="zinc-notify"
		onCheckedChange={change}
		size="md"
	/>
</div>
