# q4z (qwen4.zig)

Local inference engine for [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), written from scratch in Zig and C23. Work in progress.

## Status

Checked means there is a test or a measurement behind it.

| Part | State |
|---|---|
| Forward pass (`src/qwen4`) | Checked against a NumPy port of the reference `transformers` code on a tiny model, per layer and per token. Generates sensible text from the real checkpoint. The port itself has not been run against real `transformers` yet. |
| `q4z gen` | Works: greedy completion from the original safetensors, about 0.4 tok/s (single-threaded, weights larger than RAM). |
| Bitplane kernels (`BP2`/`BP3`/`Q4`) | Bit-exact against C oracles. Not yet used by the new engine. |
| `q4z serve` (OpenAI/Anthropic API) | Still runs the old engine in `src/model`, which does not match the reference. Do not trust its output. |
| `q4z pack` / `.qpk` | Writes files, but quantization quality has never been measured and the n-gram table is mis-packed. |
| Tokenizer | No regex pre-tokenizer yet, so it can differ from the reference on some text. |
| GPU, MTP, prefix cache, 4-bit KV | Not working or not verified. |

## Install

`install.sh` (Linux) and `install.ps1` (Windows) fetch Zig into `~/.q4z/toolchain` and build `q4z`. They have not been re-tested since the engine rewrite; building from source as below is the known-good path.

## Try it

```sh
zig build --release=fast
hf download OBLITERATUS/Qwen4-35B-A3B-OBLITERATED --local-dir model   # ~112 GB
./zig-out/bin/q4z gen --model model --prompt "The capital of France is"
```

## Tests

```sh
zig build test --release=fast
python3 tools/golden/make_golden.py   # regenerate the reference fixture (needs numpy)
```

## Docs & License

Design notes are in [`docs/`](docs/); they describe the plan, not the current state.

MIT ([LICENSE](LICENSE)). Contributions need a DCO sign-off (`git commit -s`), see [DCO.md](DCO.md).
