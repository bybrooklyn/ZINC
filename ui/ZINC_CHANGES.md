# ZInC changes to the llama.cpp UI

Upstream: see NOTICE. Code we added or changed carries a `ZInC` comment (`git grep -n ZInC ui/`).

Removed: the model picker, switching and manager, Hugging Face, voice, browser-side MCP, tools
and the agentic harness, conversation tabs, groups, pins, archive, branching and edits,
compaction, the CodeMirror input, PWA, Storybook, tests, the demo and CLI packages, IndexedDB
storage, and every file, primitive and dependency nothing reached after that.

State lives in zn (docs/29); the stores are thin clients:

- `stores/conversations`: `/zinc/conversations` (list, search, rename, delete, export). Without
  that API (an older zn) there is one unsaved chat over `/v1/chat/completions` and the old UI's
  chats read-only. Once, it offers to import the old IndexedDB chats (`utils/old-chats.ts`,
  `POST /zinc/conversations/import`).
- `stores/chat`: a turn is one POST; the SSE carries deltas and `event: zinc` tool steps,
  approvals and the title; a reply still running is replayed from `…/stream`.
- `stores/settings`: instructions, thinking, tools, theme and the system prompt (`prompt`, its
  built-in text from `/zinc/system-prompt`) from `/zinc/settings`; the rest stays in the browser.

Added, in upstream's components and style (`components/app/zinc/` unless named):

- `ZincToolsMode` (Off / Auto / Manual) and `ZincThinkingLevel` (Auto by default, Off, Low, Medium, High, Extra High) in the composer, where the model
  picker was; `ZincContextGauge`, upstream's context dial fed by the last reply and `/props`.
- `ChatMessageToolSteps`, `ChatMessageSources`: compact tool-step lines (upstream's trace row),
  numbered sources under the answer; the permission card asks Allow / Always / Deny and badges
  an approval asked after untrusted content.
- Settings sections Admin (`/zinc/admin`, restart) and MCP servers (`/zinc/mcp`); in General,
  "System prompt" (on/off, personality, verbosity, reasoning, the editable text, instructions,
  for API clients) in upstream's field styles.
- `ZincStatsPanel` (`/zinc/stats`), `ZincSetupWizard` (`zn setup --web`), `ZincNotifySetting`
  (opt-in "Notify when a reply is ready", key `zincNotify`).
- `zinc/rich/`: opt-in "Rich answers (experimental)" (key `zincRich`, off by default): a turn
  sends `settings.rich`, and valid ```` ```zinc-ui ```` JSON blocks in an answer render as a table,
  chart, card, steps or follow-up buttons; anything else stays markdown
  (docs/research/openui-2026-12.md). `bun run test` runs its tests.
- `mock/server.ts`: a dev mock of docs/29; `scripts/dead-files.ts`: the reachability check.
- `utils/safe-url.ts`: links from model output keep only http(s), mailto, `#` and relative
  hrefs (Markdown links, the image fallback, which also escapes its URL); `bun test`.
- Live headlines: the closed reasoning block shows one line while it streams, a headline read off the thinking (`utils/headline.ts`, the rules of `src/tok/headline.zig`) and a timer, in place of the last raw lines; click opens the whole.
