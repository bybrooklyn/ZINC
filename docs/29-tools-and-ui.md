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
- `{"type":"tool_approval","id":"t1","name":"run_code","args":{...}}`: manual mode; the turn waits
- `{"type":"tool_end","id":"t1","ok":true,"summary":"Read 4 pages","ms":812,"preview":"…",
   "sources":[{"n":1,"title":"…","url":"…"}],"files":[{"name":"plot.png","url":"/zinc/files/…"}]}`
- `{"type":"title","title":"…"}`: the conversation got an automatic title
Approve: `POST /zinc/tools/approve {"conversation":id,"id":"t1","decision":"allow"|"deny"|"always"}`.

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
