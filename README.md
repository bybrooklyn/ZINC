<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/zinc-wordmark-dark.svg">
    <img src="assets/logo/zinc-wordmark-light.svg" alt="ZInC, zig inference core" width="360">
  </picture>
</p>

# ZInC (Zig INference Core)

A from-scratch inference engine for [`Qwen4-35B-A3B`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED) (35B MoE, 3B active) on a consumer PC. One `zn` binary, written in Zig, C and CUDA, with a chat UI built in.

## Speed

Measured on an RTX 3070 Ti (8 GB) + Ryzen 9700X + 30 GB DDR5, with a desktop running:

| | tok/s |
|---|---|
| Decode, short prompt | **~53** |
| Decode, after an 8K-token prompt | **~50** |
| Prefill, 8K tokens | **~245** |
| Web UI, real use | 25-48 (46 avg) |

Routed experts run on the CPU (AVX-512, at the DRAM read limit); the rest of the model runs on the GPU. Expert quality: KL 0.0675 vs BF16 (GPTQ + rotation, ~3.5 bits). Details and history: [docs/22](docs/22-roadmap-status.md).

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

`zn` alone lists the main commands.

From a checkout: `just build && just serve`. `just` lists every task.

**Needs:** Linux, an AVX-512 CPU with VNNI/GFNI (Zen 4+ / Ice Lake+), an NVIDIA GPU (compute 6.1+, i.e. GTX 10-series or newer; 8 GB+), ~30 GB RAM, ~150 GB disk. No root needed to keep the experts in RAM: zn locks them if the memlock limit allows, else uses a cgroup floor where the slices above grant one, else copies them into RAM; `zn doctor` says which, and lists the optional root-only changes (a `limits.conf` memlock line, or `MemoryMin=` on the user slices).

## What it does

- **Chat UI** (our fork of llama.cpp's, built with bun and compiled into the binary: stats panel, model settings, thinking levels) and **APIs**: OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/responses`. Works with Claude Code, Codex and pi (`zn claude`, `zn codex`, `zn pi`).
- **Images** (PNG/JPEG), **tool calls**, **JSON / schema-constrained output**, thinking levels.
- **Long context**: 1M tokens by default (`--ctx`), a cap, not a reservation; sparse attention and a paged KV cache that grows as used; several conversations at once, each keeping its own prompt cache.
- **Quantizer** built in: GPTQ + Hadamard rotation, per-layer mixed precision (`zn quant`, `zn alloc`), quality checks (`zn kld`, `zn gate`).
- **Speculative decoding** with the MTP head (`--mtp`), plus `zn mtp-tune` to adapt the head to your model.

## More

- [docs/27](docs/27-status.md): detailed status of every part, commands and flags.
- [docs/](docs/): design notes; [docs/26](docs/26-scheduler-design.md) is the scheduler plan.
- `zn bench model` (`just perf`) measures speed and quality on your machine.

Dual-licensed [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Contributions need a DCO sign-off ([DCO.md](DCO.md)). Bundled: Wuffs (Apache-2.0 OR MIT), the llama.cpp chat UI (MIT). The model weights are Qwen's (Apache-2.0).
