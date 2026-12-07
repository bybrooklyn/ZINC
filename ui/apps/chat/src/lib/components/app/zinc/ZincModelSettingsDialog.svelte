<script lang="ts">
	// ZInC: the model's instructions, context window and sampling in one dialog. Saved in
	// local storage through the settings store, so every request carries them.
	import { Button } from '@ggml-org/llama-ui/ui/button';
	import * as Dialog from '@ggml-org/llama-ui/ui/dialog';
	import { Input } from '@ggml-org/llama-ui/ui/input';
	import { Switch } from '@ggml-org/llama-ui/ui/switch';
	import { Textarea } from '@ggml-org/llama-ui/ui/textarea';
	import { SETTINGS_KEYS } from '#lib/constants/index.ts';
	import { serverStore, settingsStore } from '#lib/stores/index.ts';
	import { allowNotifications } from './zinc-notify.ts';

	interface Props {
		open: boolean;
	}

	let { open = $bindable() }: Props = $props();

	const NUMBERS = [
		{ key: SETTINGS_KEYS.TEMPERATURE, label: 'Temperature', max: 2, min: 0, step: 0.05 },
		{ key: SETTINGS_KEYS.TOP_P, label: 'Top P', max: 1, min: 0.05, step: 0.01 },
		{ key: SETTINGS_KEYS.TOP_K, label: 'Top K', max: 1 << 20, min: 0, step: 1 },
		{ key: SETTINGS_KEYS.MAX_TOKENS, label: 'Max reply tokens', max: 16384, min: -1, step: 1 }
	] as const;

	let instructions = $state('');
	let context = $state('');
	let numbers = $state<Record<string, string>>({});
	let notify = $state(false);
	let notifyDenied = $state(false);

	let serverMax = $derived(serverStore.contextSize);
	let defaults = $derived(serverStore.defaultParams);

	const text = (v: unknown) => (v === undefined || v === null ? '' : String(v));

	$effect(() => {
		if (!open) return;
		const c = settingsStore.config;
		instructions = text(c[SETTINGS_KEYS.SYSTEM_MESSAGE]);
		context = text(c[SETTINGS_KEYS.MAX_CONTEXT]);
		numbers = Object.fromEntries(NUMBERS.map((n) => [n.key, text(c[n.key])]));
		notify = c[SETTINGS_KEYS.NOTIFY] === true;
		notifyDenied = false;
	});

	// turning it on asks the browser (a user gesture); a refusal turns it back off
	async function notifyChanged(on: boolean) {
		if (!on) return;
		notifyDenied = !(await allowNotifications());
		if (notifyDenied) notify = false;
	}

	let contextError = $derived.by(() => {
		if (context.trim() === '') return null;
		const n = Number(context);
		if (!Number.isInteger(n) || n < 1) return 'A whole number of tokens';
		if (serverMax && n > serverMax)
			return `At most ${serverMax.toLocaleString()} (the server's limit)`;
		return null;
	});

	function numberError(n: (typeof NUMBERS)[number]): string | null {
		const raw = (numbers[n.key] ?? '').trim();
		if (raw === '') return null;
		const v = Number(raw);
		if (!Number.isFinite(v) || v < n.min || v > n.max) return `${n.min} to ${n.max}`;
		return null;
	}

	let valid = $derived(!contextError && NUMBERS.every((n) => !numberError(n)));

	function save(event: Event) {
		event.preventDefault();
		if (!valid) return;
		settingsStore.updateConfig(SETTINGS_KEYS.SYSTEM_MESSAGE, instructions.trim());
		settingsStore.updateConfig(
			SETTINGS_KEYS.MAX_CONTEXT,
			context.trim() === '' ? undefined : Number(context)
		);
		for (const n of NUMBERS) {
			const raw = (numbers[n.key] ?? '').trim();
			settingsStore.updateConfig(n.key, raw === '' ? undefined : Number(raw));
		}
		settingsStore.updateConfig(SETTINGS_KEYS.NOTIFY, notify);
		open = false;
	}
</script>

<Dialog.Root bind:open>
	<Dialog.Content class="max-h-[90dvh] overflow-y-auto sm:max-w-lg" data-slot="zinc-model-settings">
		<Dialog.Header>
			<Dialog.Title>Model settings</Dialog.Title>
			<Dialog.Description>Kept in this browser and sent with every message.</Dialog.Description>
		</Dialog.Header>

		<form class="space-y-4" onsubmit={save}>
			<div class="space-y-1.5">
				<label class="text-label" for="zinc-instructions">Instructions</label>
				<Textarea
					bind:value={instructions}
					class="min-h-28"
					id="zinc-instructions"
					placeholder="You are a helpful assistant. Answer briefly and ask when something is unclear."
				/>
				<p class="text-caption text-muted-foreground">Sent as the system message.</p>
			</div>

			<div class="space-y-1.5">
				<label class="text-label" for="zinc-context">Context window (tokens)</label>
				<Input
					bind:value={context}
					id="zinc-context"
					inputmode="numeric"
					placeholder={serverMax ? `${serverMax.toLocaleString()} (server limit)` : 'server limit'}
				/>
				<p class="text-caption {contextError ? 'text-destructive' : 'text-muted-foreground'}">
					{contextError ??
						'Prompt plus reply. A conversation that outgrows it is refused; start a new one or raise it.'}
				</p>
			</div>

			<div class="grid grid-cols-2 gap-3">
				{#each NUMBERS as n (n.key)}
					{@const err = numberError(n)}
					{@const def = defaults?.[n.key as keyof typeof defaults]}
					<div class="space-y-1">
						<label class="text-label" for="zinc-{n.key}">{n.label}</label>
						<Input
							bind:value={numbers[n.key]}
							id="zinc-{n.key}"
							inputmode="decimal"
							placeholder={def !== undefined ? `${def} (default)` : 'default'}
						/>
						{#if err}<p class="text-caption text-destructive">{err}</p>{/if}
					</div>
				{/each}
			</div>

			<div class="space-y-1">
				<div class="flex items-center gap-2">
					<Switch bind:checked={notify} id="zinc-notify" onCheckedChange={notifyChanged} />
					<label class="text-label cursor-pointer" for="zinc-notify"
						>Notify when a reply is ready</label
					>
				</div>
				<p class="text-caption {notifyDenied ? 'text-destructive' : 'text-muted-foreground'}">
					{notifyDenied
						? 'The browser refused notifications; allow them for this site first.'
						: 'When a reply that took over 10 s finishes while this tab is in the background.'}
				</p>
			</div>

			<Dialog.Footer>
				<Button onclick={() => (open = false)} type="button" variant="secondary">Cancel</Button>
				<Button disabled={!valid} type="submit">Save</Button>
			</Dialog.Footer>
		</form>
	</Dialog.Content>
</Dialog.Root>
