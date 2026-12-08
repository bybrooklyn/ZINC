# ui

ZInC's chat UI: llama.cpp's web UI (see NOTICE), stripped to what ZInC keeps and talking to
zn's API (docs/29). What changed is in ZINC_CHANGES.md.

One package, `apps/chat`; upstream's Llama UI library (tokens, fonts, surfaces, the shadcn
primitives) lives in `apps/chat/src/lib/llama-ui`.

- Build: `just ui` (bun), or `zig build -Dui=on` to embed it in zn.
- Develop: `cd apps/chat && bun install && bun mock/server.ts & bun run dev` (the mock serves
  docs/29 with canned replies; `ZN=http://127.0.0.1:9931 bun run dev` uses a real zn).
- Check: `bun run check` (svelte-check), `bun run dead` (unreachable files and unused exports).
