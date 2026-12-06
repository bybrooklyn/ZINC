# Zinc (Zig INference Core)

Local inference engine for [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), written from scratch in Zig and C23. Work in progress.

## Status

Checked means there is a test or a measurement behind it.

| Part | State |
|---|---|
| Forward pass (`src/qwen4`) | Checked against a NumPy port of the reference `transformers` code on a tiny model, per layer and per token. Generates sensible text from the real checkpoint. The port itself has not been run against real `transformers` yet (`tools/golden/check_against_transformers.py` does that). |
| Chat format (`src/tok/chat.zig`) | 12 request shapes render byte-identical to the base model's template, and the token ids for the vendor's example match on the real tokenizer. User and tool text cannot become control tokens. |
| `q4z serve` (OpenAI/Anthropic API) | Runs the checked engine. On the real checkpoint a non-streaming chat completion returned the right answer with the reasoning split out. Streaming, the Anthropic route and tool calls have only run on the tiny model. Tool-call arguments are typed by the request's JSON schemas (tested on hand-written cases). |
| `q4z gen` | Works, raw (`--prompt`) or chat (`--user`). |
| Speed | 30 GB RAM, 8 cores, original BF16 weights: about 0.5 tok/s from a cold page cache, about 1.1 tok/s once the experts in use are cached. Each token reads ~2 GB of expert weights and the 112 GB checkpoint does not fit in RAM, so this is disk-bound. Too slow for the agent launchers. |
| Long prompts | Sparse attention (past 2,048 tokens) is checked on the tiny model only; it has not been run on the real weights. |
| Tokenizer | Pre-splits text like `tokenizer.json`'s regex (23 cases checked against Python `re` running that pattern), then BPE per piece. Not yet compared with the `tokenizers` library on the real vocabulary. |
| Web UI, ASCII-only input | `GET /` serves a chat page; `--ascii-only` (or the wizard) reduces client text to ASCII (#5). Unit-tested; neither has been used against the real model. |
| Quantized experts (#4: `q4z quant`, `--experts`) | Weight-only ternary/2/3/4-bit experts in a file beside the checkpoint (2/3/4-bit: 8.4/12.2/15.9 GiB instead of 60 GiB), f32 activations, fitted scales; `gate_up` and `down` can differ. `q4z kld` measures KL, top-token agreement and perplexity against the original weights. Kernel, quantizer and file are tested; on the tiny model (random weights) the whole path runs. One thread, real expert shapes, data in RAM: 85–134 µs per `gate_up` against 670 µs for BF16. Not yet made or measured for the real checkpoint, so no quality figure yet. |
| Bitplane kernels (`BP2`/`BP3`/`Q4`) | Tests compare them bit-for-bit with C oracles. How close the oracles are to full-precision output has not been measured. Not used by the engine yet. |
| `q4z pull --run` | Downloads the checkpoint into `~/.q4z/models/raw` (resumable, deletes nothing). Rewritten and compiled, not yet exercised. |
| `q4z pack` / `.qpk` | Left over from the old pipeline: the engine cannot load a `.qpk`, quantization quality was never measured, and the n-gram table is mis-packed. |
| GPU (`--gpu auto\|off\|N`) | CUDA, compute 7.5+. The weights every token reads (4.3 GiB) go to VRAM and their matvecs run there; experts and the n-gram table stay on the CPU. The kernel matches the CPU for every encoding, and the tiny model with every matrix on the GPU matches the reference (RTX 3070 Ti). `auto` is the default. `gen` and `kld` have run with `--gpu 0` on the tiny model; `serve`'s GPU wiring is only compiled. Nothing has run on the real checkpoint, so there is no speed figure yet. |
| MTP, 4-bit KV | Not working. The checkpoint has no MTP weights (the base `Qwen/Qwen4-35B-A3B` does). |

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
./zig-out/bin/q4z quant --model model --out experts.q4x --gate-up 3 --down 3
./zig-out/bin/q4z kld --model model --text some.txt --save ref.logits      # original weights, once
./zig-out/bin/q4z kld --model model --experts experts.q4x --ref ref.logits
./zig-out/bin/q4z serve --model model --experts experts.q4x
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
