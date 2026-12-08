# Zinc (Zig INference Core)

Qwen4-35B-A3B, a 35-billion-parameter model, running on a gaming PC with an 8 GB graphics card. One binary, `zn`, written in Zig, C and CUDA.

## This should not work

The model download is about 104 GB. The graphics card holds 8 GB. The machine Zinc is built on has 30 GB of RAM, a Ryzen 9700X and an RTX 3070 Ti from 2021, with a desktop and a browser open the whole time.

It runs at about 53 tokens a second.

Only about 3B of the 35B parameters work on any one token. The model has 256 experts per layer and each token asks a few of them, so Zinc keeps what every token needs on the GPU and runs the experts on the CPU with AVX-512. That is about 13 GB of experts, squeezed to roughly 3.5 bits a weight. Another table of about 22 GB never leaves the SSD. Every token reads 16 small rows of it from disk while the rest of the model works.

The context window is 1M tokens by default.

Zinc was started from an empty folder on 5 December 2026.

## Speed today

Measured on that machine, desktop running:

| | tok/s |
|---|---|
| Decode, short prompt | **~53** |
| Decode, after an 8K-token prompt | **~50** |
| Prefill, 8K tokens | **~245** |
| Web UI, real use | 25-48 (46 avg) |

Expert quality: KL 0.0675 against BF16 (GPTQ + rotation, ~3.5 bits). Details and history: [docs/22](docs/22-roadmap-status.md).

## Targets

Where the work in progress should take it. Bold on purpose, with the reasons. Each row gets a measured number when its work lands.

A token takes about 19 ms today: about 7 ms for the GPU to read the trunk, about 7 ms for the CPU to read 8 experts a layer from RAM, and 4-5 ms of handing work between them. Every part has someone working on it, and the gains multiply.

| | today | target | this hardware's limit | how |
|---|---|---|---|---|
| Decode | ~53 tok/s | 100-140 tok/s | ~200 tok/s | A 4-bit trunk halves the GPU's read and frees VRAM. The freed VRAM holds more experts (replays of real routing hit 69% with a 3.1 GB cache), so most expert reads move from RAM to the GPU. Tighter experts and one GPU graph a token do the rest. The limit is reading even a 4-bit trunk once a token. |
| Decode, prose, with MTP | ~53 tok/s | 110-150 tok/s | | Prose drafts land 1.8 tokens a round. |
| Decode, code and math, with MTP | ~53 tok/s | 160-220 tok/s | | Drafts already get 3.3-3.5 tokens accepted a round, and one trunk read checks all of them. The draft head costs 9.8 ms and has to get under 1 ms. |
| Prefill, 8K tokens | ~245 tok/s | 5,000-8,000 tok/s | ~15,000 tok/s | Chunks of up to 16K tokens, attention on the GPU, int8 tensor cores. The new kernels already do 1,900-3,100 tok/s in synthetic tests with small chunks. The limit is the tensor cores. |
| First token after a 32K prompt | ~2 min | 4-7 s | | The same fix. |
| A 16 GB RAM machine | does not fit | runs, slower | | `--lite` keeps the busiest experts in 8 GB of RAM and reads the rest from the SSD. |

## Run it

```sh
curl -fsSL https://raw.githubusercontent.com/bybrooklyn/ZInC/main/install.sh | bash
```

That installs `zn`, checks your machine (`zn doctor`) and runs `zn setup`: download (~104 GB), quantize the experts (~15 min), done. Then:

```sh
zn serve      # chat UI + OpenAI/Anthropic APIs at http://127.0.0.1:8080
zn chat       # chat in the terminal (uses the running server)
zn status     # or zn stop
```

`zn` alone lists the main commands. From a checkout: `just build && just serve`. `just` lists every task.

**Needs:** Linux, an x86-64 CPU with AVX2 (AVX-512 with VNNI/GFNI, Zen 4+ / Ice Lake+, runs the experts faster), an NVIDIA GPU (compute 6.1+, GTX 10-series or newer, 8 GB+), ~30 GB RAM, ~150 GB disk. No root needed: `zn doctor` says how the experts are kept in RAM on your machine and lists the optional root-only changes.

## What it does

- **Chat UI** (a fork of llama.cpp's, compiled into the binary) and **APIs**: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/responses`. Works with Claude Code, Codex and pi (`zn claude`, `zn codex`, `zn pi`).
- **Images** (PNG/JPEG), **tool calls** (web search, page reading, files, a sandbox), **JSON / schema-constrained output**, thinking levels.
- **Long context**: 1M tokens, a cap and not a reservation. The KV cache is paged and grows as it is used. Several conversations at once, each with its own prompt cache.
- **Quantizer** built in: GPTQ + Hadamard rotation, per-layer mixed precision (`zn quant`, `zn alloc`), quality checks (`zn kld`, `zn gate`).
- **Speculative decoding** with the MTP head (`--mtp`), and `zn mtp-tune` to adapt the head to your model.

## More

- [docs/27](docs/27-status.md): status of every part, commands and flags.
- [docs/](docs/): design notes.
- `zn bench model` (`just perf`) measures speed and quality on your machine.

Dual-licensed [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Contributions need a DCO sign-off ([DCO.md](DCO.md)). Bundled: Wuffs (Apache-2.0 OR MIT), the llama.cpp chat UI (MIT). The model weights are Qwen's (Apache-2.0).
