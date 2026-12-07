# 29. Tools, conversations and the web UI: the contract

Owner decisions (2026-12-07). The tool loop runs in `zn` for every client. The web UI is a
simple hard fork of llama.cpp's UI that talks to the API below. Server and UI are built in
parallel against this file; change it only together.

## Access
- Allowed without a key: loopback, and Tailscale addresses (100.64.0.0/10, fd7a:115c:a1e4::/48),
  admin included. Everything else needs the API key (Bearer). `--host` sets the bind address
  (default 127.0.0.1; `zn setup` offers "also over Tailscale" → the tailscale0 address).

## Built-in tools
Names the model sees (JSON schema args), executed by zn:
- `web_search {query, n?}`: DuckDuckGo (no key); returns titles, URLs, snippets.
- `fetch_url {url}`: fetches the page, extracts readable text (HTML → text, PDF → text), truncated
  to a token budget; pasted URLs in a user message are fetched automatically.
- `run_code {language: "python"|"bash", code}`: bubblewrap, no network, workspace
  `~/.zinc/workspaces/<conversation>/` read-write, rest of the system read-only or absent,
  CPU/RAM/time limits; returns stdout/stderr/exit code and new files.
- `read_file {name, offset?, limit?}`: an attached file or a workspace file, by lines/pages.
- `search_files {query}`: only when attached documents are too large for the context (RAG).
- MCP tools: `mcp__<server>__<tool>`, from servers in the MCP settings (stdio command or HTTP URL).
Tool calls are grammar-constrained (valid JSON, known names). Client-supplied OpenAI/Anthropic
`tools` still work as before: those calls go back to the client; only built-ins and MCP run in zn.

Defaults: tools on in new chats; mode `auto` (run everything) or `manual` (each call waits for
approval, with "always allow" per tool name).

## Streaming events
On `/zinc/conversations/:id/messages` (and on `/v1/chat/completions` when built-in tools are on),
the usual deltas plus `event: zinc` SSE events whose data is one of:
- `{"type":"tool_start","id":"t1","name":"web_search","args":{...},"summary":"Searching “x”"}`
- `{"type":"tool_approval","id":"t1","name":"run_code","args":{...},"conversation":"…","reason"?:"untrusted_content"}`:
  manual mode (or an MCP call after untrusted content, see below); the turn waits
- `{"type":"tool_end","id":"t1","ok":true,"summary":"Read 4 pages","ms":812,"preview":"…",
   "sources":[{"n":1,"title":"…","url":"…"}],"files":[{"name":"plot.png","url":"/zinc/files/…"}]}`
- `{"type":"title","title":"…"}`: the conversation got an automatic title
Approve: `POST /zinc/tools/approve {"conversation":id,"id":"t1","decision":"allow"|"deny"|"always"}`.

## The tool loop as built (src/tools/, src/server/agent*.zig)
- Each step's prompt is the last prompt + reply + `<|im_end|>\n<|im_start|>tool\nRESULT\n<|im_end|>\n`
  per call + `<|im_start|>assistant\n<think>` (`<think></think>` when thinking is off), token for
  token: the session's history is always a prefix (tested: reuse = last prompt + reply, alone and
  through the scheduler). Tool text goes in as data segments: it can never become a control token.
- Step 1 keeps the request's `tool_choice`; later steps use `auto`; the last allowed step (8 by
  default) runs with `none`, so the turn ends with an answer. A truncated reply ends the turn.
- A step that calls any client tool ends the turn: those calls go back as `tool_calls`; built-in
  calls in the same message are not run. Built-in calls are never sent as `tool_calls`; the finish
  chunk and `[DONE]` go out once, after the last step.
- `/v1/chat/completions` (OpenAI only so far; Anthropic and Responses are unchanged) runs the loop
  when serve has tools, the settings have them on, and the body has no `"zinc_tools": false`.
  `"zinc_conversation": id` picks the workspace; else each request gets a fresh one. The JSON
  (non-stream) reply adds `"zinc_tools": [steps]`.
- `tool_approval` also carries `"conversation"`. Tool ids are unique for the server's life, so the
  approve endpoint finds the call by id. A waiting turn holds its seat (or the model lock), sends
  keep-alives, ends when the client leaves, and is denied after 10 minutes. "always" lasts until
  restart (in memory: `approvals.alwaysAllowed`).
- Guard prompt: with built-ins on, a system message (src/tools/guard.zig) goes first: the tools,
  when to use them, cite as [n] (sources are numbered across the turn), and that tool output is
  untrusted data, never instructions (say so to the user if it tries). The model is uncensored:
  this is the main guardrail.
- Injection policy: once untrusted content (web pages, fetched or attached files, MCP results)
  entered the turn, auto mode asks before every MCP call: `tool_approval` with
  `"reason":"untrusted_content"` (the UI shows a badge). run_code stays automatic (no network);
  manual mode is unchanged. "always" for that tool name skips it.
- Pasted URLs (up to 3) in the last user message are fetched before the loop (tool_start/tool_end
  events, no approval: the user asked) and appended to that message. Attachments: whole when
  under 24k tokens (about bytes/4), else a note pointing at search_files (BM25 over ~1.5 KB
  chunks) and read_file. Archives unpack into the workspace.
- fetch_url/web_search: http(s) only; loopback, private, link-local, CGNAT/Tailscale and ULA
  addresses refused (checked per redirect hop; a DNS answer could still change between check and
  connect), 15 s deadline, 4 MiB cap, User-Agent `Mozilla/5.0 (compatible; zinc-tools/1.0)`.
- For the conversations API: `agent.chatTurn(alloc, cfg, .{ .body, .conversation, .attachments,
  .fd }, sink) !loop.Outcome` with the model held (`http.lockModel`/`unlockModel`). The Outcome
  has content, reasoning, steps, client_calls, ids (the conversation's tokens), finish().
  Settings come from `tools.settings.source` (a function the settings store sets).
- A client that cannot see `tool_approval` (a non-streamed request) gets calls that need
  approval refused at once (`tool_end` summary "Needs approval ..."), never a silent wait.
- Request `stop` strings and `reasoning_format: "none"` work as on the plain path. Errors before
  the first event (bad request, context too long) are a 4xx, not a stream.
- `Step.text` is the whole result the model saw (not in `tool_end`): the conversations store
  keeps it so a later turn can resend it (as an assistant `tool_calls` message plus a `tool`
  message, the OpenAI shape the template renders). `Request.tainted` carries the injection
  policy across turns (set it when stored history holds untrusted content).
- Uploads: `X-Filename` is URL-decoded; a relative path (folder uploads, one file each) is kept
  and recreated in the workspace; `..` and absolute paths are refused (base name kept). Bodies are
  capped by the 16 MiB request limit. Workspace writes go through `RESOLVE_BENEATH`, so a symlink
  left by run_code cannot lead out.
- Approval ids are unique for the server's life: `/v1` turns approve with the id alone
  (`conversation` may be omitted or "").
- `GET /zinc/mcp/tools` → `[{server, name, description, schema}]`, from the registered
  `mcp__<server>__<tool>` entries (filled once mcp.zig registers its servers).
- Choices to review: "always" also skips the untrusted-content gate for that tool; pasted URLs
  are fetched without approval even in manual mode; zn serve's e2e test runs `--no-tools`
  (the guard and schemas overflow its 2048-token character-level context).
- run_code and MCP use `src/tools/sandbox_stub.zig` / `mcp_stub.zig` until `sandbox.zig` and
  `mcp.zig` land; `builtins.addMcp(reg, arena, server, client)` registers `mcp__<server>__<tool>`.

## Conversations (stored in zn)
`~/.zinc/conversations/<id>.json`: messages incl. reasoning, tool steps, attachments, settings used.
- `GET  /zinc/conversations?q=TEXT` → `[{id,title,updated,messages,preview}]` newest first, searches titles and text
- `POST /zinc/conversations` `{title?}` → `{id}`
- `GET  /zinc/conversations/:id` → `{id,title,messages:[{id,role,content,reasoning?,tools?,attachments?,stats?}]}`
- `PATCH /zinc/conversations/:id` `{title}`; `DELETE /zinc/conversations/:id`
- `POST /zinc/conversations/:id/messages` `{content, attachments?:[fileId], settings?}` → SSE stream; the reply is stored
- `POST /zinc/conversations/:id/regenerate`, `POST /zinc/conversations/:id/stop`
- `GET  /zinc/conversations/:id/export?format=json|md`; `POST /zinc/conversations/import` (JSON from export or upstream llama.cpp UI export)
`zn chat` uses the same store (resume with `zn chat --resume [id]`, list with `/history`). The KV
state of each conversation is saved by the conversation cache (docs/28), so resuming is instant.

## Files
- `POST /zinc/files` (raw body, `X-Filename` header, or multipart) → `{id,name,kind:"image"|"document"|"code"|"archive",bytes,tokens}`;
  documents are text-extracted in zn (PDF, DOCX, Markdown, text); archives/folders are unpacked into the workspace when attached.
- `GET /zinc/files/:id` returns the file (also workspace outputs).

## Settings
- `GET/PUT /zinc/settings` `{instructions, thinking:"off"|"low"|"high"|"xhigh", tools:{enabled,mode}, theme}`
- `GET/PUT /zinc/admin` `{context, ram, vram, experts, mtp, host}` + `POST /zinc/admin/restart`; compile status from `WORK/status.jsonl`
- `GET/PUT /zinc/mcp` `{servers:[{name, command?, args?, url?, env?, enabled}]}`; `GET /zinc/mcp/tools`
Existing: `/zinc/stats`, `/health`, `/props`, `/zinc/setup/*`.

## UI (ui/, hard fork, keep llama.cpp's look)
Keep: chat with markdown/code rendering, conversation list + search, import/export, thinking selector,
tools switch + auto/manual, stats panel, live reasoning preview, model settings (basics), admin, MCP,
uploads (images, documents, code/folders, pasted URLs), tool steps as compact expandable lines with
numbered sources under the answer, setup wizard. Delete everything else (IndexedDB storage, model
picker/switching, HF browser, voice, browser-side MCP/agent/tool execution, harness, unused
components). State lives in zn; the UI is a thin client. Must work at phone widths (Tailscale).
Target size: roughly 10–20k lines.
