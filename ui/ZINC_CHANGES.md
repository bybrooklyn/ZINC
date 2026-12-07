# ZInC changes to the llama.cpp UI

Upstream: see NOTICE. Code we added or changed carries a `ZInC` comment, so
`git grep -n ZInC ui/` finds every change.

New, in `apps/chat/src/lib/components/app/zinc/`:

- `ZincToolbar`: buttons at the top right for the stats panel and the model settings
  (mounted in `routes/(chat)/+layout.svelte`).
- `ZincStatsPanel` + `zinc-stats.ts`: polls `GET /zinc/stats` every 1.5 s, only while it is
  open. Shows CPU (overall and per core), RAM, ZInC's RSS, swap, GPU use, VRAM,
  temperature and power, prefill and decode tok/s, context, where the experts are, and
  expert-cache hits.
- `ZincModelSettingsDialog`: instructions (the system message), context window, temperature,
  top P, top K, max reply tokens. Stored in local storage by the settings store.
- `ZincSetupWizard`: first-run setup over the chat while `GET /zinc/setup/status` says the
  server is in setup mode (`zn setup --web`): model download, experts file, MTP head, GPU and
  context choice with progress, then "Start chatting" restarts the server as `zn serve`.
- `ZincThinkingLevel`: Off / Low / High / Extra high in the composer, in place of the model
  picker (which showed the checkpoint folder name, e.g. "raw"). Off is sent as
  `enable_thinking: false`; the others go as `reasoning_effort`.
- `zinc-notify.ts`: a browser notification when a reply that took over 10 s finishes while
  the tab is hidden. Opt-in: a switch in `ZincModelSettingsDialog` (it asks the browser for
  permission when turned on), stored as the `zincNotify` setting.

Changed:

- `ChatForm.svelte`, `ChatFormActions.svelte`: `ZincThinkingLevel` in place of `ModelsSelector`.
- `ChatMessageReasoningBlock.svelte`: a closed reasoning block shows the last 3 lines of the
  trace, live while it streams (it reads only the last 600 characters), fading at the top.
  Click it to open the full trace.
- Settings: a new `zincMaxContext` key (`settings-keys`, `settings.constants`). The chat store
  sends it as `max_context`, and `chat.service.ts` puts it in the request (types in
  `api.d.ts` and `settings.d.ts`).
- `chat/index.svelte.ts`: times each reply and calls `zinc-notify.ts` when it is done;
  `settings-keys`: `NOTIFY` (`zincNotify`).
- `app.constants.ts`: the app is called ZInC.
- `heic-to-jpeg.ts`: no HEIC decoder from the CDN (the UI calls nothing but the server); HEIC
  attachments are refused.
- Builds with bun: `bun.lock` replaces `package-lock.json` in each package.
