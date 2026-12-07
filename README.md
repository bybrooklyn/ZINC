# Zinc (Zig INference Core)

Local inference engine for [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), written from scratch in Zig and C23. Work in progress.

## Status

Checked means there is a test or a measurement behind it.

| Part | State |
|---|---|
| Forward pass (`src/qwen4`) | Checked against a NumPy port of the reference `transformers` code on a tiny model, per layer and per token, and that port matches real `transformers` (torch 2.15 CPU): logits within 5e-6 over the whole sequence and token by token with the cache, hidden states within 1.2e-5 (`tools/golden/check_against_transformers.py`). Generates sensible text from the real checkpoint and has completed a Codex session. |
| Chat format (`src/tok/chat.zig`) | 12 request shapes render byte-identical to the base model's template, and the token ids for the vendor's example match on the real tokenizer. User and tool text cannot become control tokens. |
| `q4z serve` (OpenAI, Anthropic and Responses APIs) | Runs the checked engine. `/v1/chat/completions`, `/v1/messages` and `/v1/responses` (what Codex speaks), streaming or not; tool-call arguments are typed by the request's schemas. Each prompt's end state is snapshotted, so an agent's next turn only prefills what is new. On the real checkpoint a non-streaming chat completion returned the right answer with the reasoning split out; the streaming routes and tool calls have run on the tiny model and against captured Codex requests, and Codex has completed a full session against the real model (see launchers). Connections are threaded: health and model lists answer during a generation; long prefills send keep-alive events and resume if the client reconnects. |
| `q4z gen` | Works, raw (`--prompt`) or chat (`--user`). |
| Speed | RTX 3070 Ti (8 GB), 8 cores, 30 GB RAM, 3-bit experts in RAM, 1,275-token prompt: prefill 31 tok/s, generation 11 tok/s. Prefill runs chunks of up to 512 tokens layer by layer, so each weight is read once per chunk (`gen` prints where the time goes). With the original BF16 experts generation is disk-bound: 3.6 tok/s with the GPU, 2.0 without. |
| Long prompts | Sparse attention (past 2,048 tokens) is checked on the tiny model only. The KV cache is BF16: 20 KiB a token for the real model, so 100K tokens is about 2 GB. |
| Tokenizer | Pre-splits text like `tokenizer.json`'s regex, then BPE per piece. Matches the reference `tokenizers` library (0.23) token for token on the real vocabulary across 114 files (every doc and source file here) plus a Unicode stress text (CJK, emoji with joiners, combining marks, RTL scripts, CRLF, digit runs): `q4z tokenize` and `tools/golden/tokcmp.py`. |
| Web UI, ASCII-only input | `GET /` serves a chat page; `--ascii-only` (or the wizard) reduces client text to ASCII (#5). Unit-tested; neither has been used against the real model. |
| Quantized experts (#4: `q4z quant`, `q4z calib`) | Weight-only 2/3/4-bit experts in a file beside the checkpoint (8.4/12.2/15.9 GiB instead of 60 GiB), fitted scales, optionally weighted by calibrated input importance (`q4z calib`, `quant --imatrix`). `serve` and `gen` load `~/.q4z/models/experts.q4x` when it exists (`--experts none` for BF16). Real model against the original weights, 511 positions of `docs/04`: calibrated 3-bit mean KL 0.110 nats (p99 0.67), same top token 84.5%, perplexity 6.25 vs 6.34; uncalibrated 3-bit 0.132; 2-bit 0.39 and 2/3-bit 0.31 are too lossy. |
| Bitplane kernels (`BP2`/`BP3`/`Q4`) | Tests compare them bit-for-bit with C oracles. How close the oracles are to full-precision output has not been measured. Not used by the engine yet. |
| `q4z pull --run` | Downloads the checkpoint into `~/.q4z/models/raw` (resumable, deletes nothing). Rewritten and compiled, not yet exercised. |
| `q4z pack` / `.qpk` | Left over from the old pipeline: the engine cannot load a `.qpk`, quantization quality was never measured, and the n-gram table is mis-packed. |
| GPU (`--gpu auto\|off\|N`) | CUDA, compute 7.5+. The weights every token reads (4.3 GiB) go to VRAM; matvecs and prefill's batched multiplies run there; experts and the n-gram table stay on the CPU. Kernels match the CPU for every encoding and the tiny model on the GPU matches the reference. On the real checkpoint it gives identical output to the CPU path at about 1.8x the speed. `auto` is the default. |
| MTP, 4-bit KV | Not working. The checkpoint has no MTP weights (the base `Qwen/Qwen4-35B-A3B` does). The KV cache is BF16, not 4-bit. |
| Agent launchers (`q4z claude`, `codex`, `pi`) | Start the agent against the local server. `q4z codex` sets q4z up as a Responses provider and turns off MCP servers, apps, memories, plugins, browser/image tools and web search (first request 806 KB -> 38 KB); `q4z claude` skips MCP servers (62 KB). **Codex 0.174 on the real model fixed a planted bug end to end**: read the file, edited it, ran a check and reported, four model turns in about 11 minutes, each follow-up turn resuming from the previous prompt's snapshot. Claude Code's requests parse and render; a full Claude Code session has not been run yet. |

## Branches

`main` has run its tests, except the `q4z pull` rewrite, which was only compiled. The old `untested` branch is merged. `gui/` is a desktop GUI that talks to `q4z serve` (`cd gui && zig build run`, from PR #6); it has not been run against the real model.

## Install

`install.sh` (Linux) and `install.ps1` (Windows) fetch Zig into `~/.q4z/toolchain` and build `q4z`. They have not been re-tested since the engine rewrite; building from source as below is the known-good path.

## Try it

```sh
zig build --release=fast
hf download OBLITERATUS/Qwen4-35B-A3B-OBLITERATED --local-dir model   # ~112 GB
./zig-out/bin/q4z gen --model model --user "What is 17 * 3?"

./zig-out/bin/q4z serve --model model          # http://127.0.0.1:8080
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 * 3?"}],"max_tokens":64}'
```

Quantized experts (one-time conversion, then load the file each run):

```sh
./zig-out/bin/q4z quant --model model --measure 10                       # compare formats on one layer
./zig-out/bin/q4z calib --model model --text other.txt --out imatrix.cal  # not the KL text
./zig-out/bin/q4z quant --model model --out ~/.q4z/models/experts.q4x --gate-up 3 --down 3 --imatrix imatrix.cal
./zig-out/bin/q4z kld --model model --text some.txt --save ref.logits      # original weights, once
./zig-out/bin/q4z kld --model model --experts ~/.q4z/models/experts.q4x --ref ref.logits
./zig-out/bin/q4z serve --model model                                     # picks up experts.q4x
```

## Tests

`just` lists the common tasks (`just ci` before a push; recipes marked "real model" map the 112 GB checkpoint).

```sh
zig build test --release=fast
python3 tools/golden/make_golden.py   # regenerate the reference fixture (needs numpy)
```

## Docs & License

Design notes are in [`docs/`](docs/); they describe the plan, not the current state.

MIT ([LICENSE](LICENSE)). Contributions need a DCO sign-off (`git commit -s`), see [DCO.md](DCO.md).
