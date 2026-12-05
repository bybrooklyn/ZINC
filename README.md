# q4z (qwen4.zig)

Fast local inference engine for [`OBLITERATUS/Qwen4-35B-A3B-OBLITERATED`](https://huggingface.co/OBLITERATUS/Qwen4-35B-A3B-OBLITERATED), written from scratch in Zig, C23, x86-64 AVX-512/AVX2 assembly, and raw GPU driver APIs (CUDA PTX, ROCm HIP, Intel Level Zero — zero `nvcc`, zero external deps).

Built for real consumer hardware (single or multi-GPU, 16–32 GB RAM) and coding agents (`claude`, `codex`, `pi`, `hermes`).

## Install

Linux:
```sh
curl -fsSL https://raw.githubusercontent.com/bybrooklyn/qwen4.zig/main/install.sh | bash
```

Windows (PowerShell):
```powershell
irm https://raw.githubusercontent.com/bybrooklyn/qwen4.zig/main/install.ps1 | iex
```

The script installs Zig locally into `~/.q4z/toolchain`, compiles `q4z` with `-Dcpu=native --release=fast`, and checks your hardware.

## Usage

```sh
# 1. Pull & stream-pack the model (packs shard-by-shard to save SSD writes)
q4z pull

# 2. Start the local OpenAI + Anthropic server on 127.0.0.1:8080
q4z serve --model ~/.q4z/models/qwen4.qpk --tokenizer ~/.q4z/models/tokenizer.json

# 3. Launch your coding agent against localhost
q4z claude
q4z codex
q4z pi --persist
q4z hermes
```

Other commands: `q4z status`, `q4z preflight`, `q4z pack`, `q4z inspect <file.qpk>`, `q4z bench`.

## Why it's fast on tight hardware

- **Zero-table bitplane kernels (`BP2` ternary, `BP3`, `Q4`) + Hadamard rotation:** `181–196 G-MAC/s/core` on Zen 5 AVX-512 (with AVX2 and portable fallbacks), bit-exact against C23 scalar oracles.
- **Hardware-tailored packing:** Sizes the per-expert `BP2`/`BP3`/`Q4` mix to your machine's RAM, skips unused vision weights, and compresses the 20.5B Layer-2 Engram/PLE table to INT8 mmap'd off NVMe (0 VRAM).
- **Multi-GPU & multi-vendor:** Pools VRAM across mixed GPUs (Pascal `sm_61` through Blackwell `sm_120`, plus ROCm HIP and Intel Level Zero backends) via runtime `dlopen` — no CUDA toolkit required.
- **Unified KV + GDN prefix cache:** Blake3-indexed 256-token pages store both the 10-layer QSA KV cache and 30-layer GDN recurrent state snapshots so coding agents resume 30K+ prompts in ~0 ms.
- **Native MTP speculative decoding:** Lossless draft verification using Qwen4's built-in MTP head.

## Build from source

```sh
zig build -Dcpu=native --release=fast
zig build test --release=fast
zig build bench --release=fast
```

## Docs & License

Architecture notes, hardware budgets, and test gates live in [`docs/`](docs/20-q4z-architecture-and-ux.md).

Licensed under the [MIT License](LICENSE). Contributions require a [Developer Certificate of Origin](DCO.md) sign-off (`git commit -s`).
