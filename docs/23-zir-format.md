# 23 — ZIR, the downloadable model package (stages 1 and 2)

The audit's §6 (IR-01, IR-02, IR-03, IR-08, IR-09). Users download ready-to-run quantized files
instead of the 104 GiB BF16 checkpoint plus a `zinc quant` run. Stage 1 (built) is the format, a
converter and a verifier. Stage 2 (built) is the engine loading a package. Stage 3 is download,
signing and publishing. Code: `src/zir/`, CLI `src/cli/zir.zig`.

```
zinc zir build --model DIR --experts FILE --out DIR [--mtp FILE] [--no-vision] [--ple-q8]
              [--ple-codec q8g128|q4g32] [--shard-mib N] [--repo ID] [--revision SHA]
zinc zir verify [--allow-missing-optional] DIR
zinc gen|serve|kld --model PKG ...
```

## Layout

```
pkg/manifest.json          the manifest (UTF-8 JSON, at most 16 MiB)
pkg/shards/<sha256 hex>    immutable shards; the file name is the SHA-256 of the file
```

All binary data is little-endian. A shard's name comes from its hash, never from a path in
the manifest, so a manifest cannot name a file outside `shards/`. Shards hold data only: no
code, scripts or pickles. `chat_template.jinja` is shipped for other clients. zinc does not
read it, because its chat format is built in (`src/tok/chat.zig`). `verify` ignores files in
`shards/` that the manifest does not list, such as leftovers from an interrupted build.

## Manifest (schema 1)

```json
{
 "format": "zir", "schema": 1, "arch": "qwen4_moe",
 "provenance": { "upstream_repo": "Qwen/Qwen4-35B-A3B", "upstream_revision": "<40 hex>",
   "license": "Apache-2.0", "notice": "...", "modified": "...", "converter": "zinc zir build" },
 "requires": ["arch.qwen4_moe", "experts.q4zb1", "codec.raw", "codec.q8r64"],
 "shards": [{ "sha256": "<64 lowercase hex>", "bytes": 1659 }, ...],
 "components": [{ "name": "trunk", "optional": false, "entries": [
   { "name": "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "kind": "tensor",
     "dtype": "bf16", "shape": [8192, 2048], "codec": "q8r64", "exact": false,
     "parts": [{ "shard": 3, "offset": 0, "bytes": 17301504 }] } ] }, ...]
}
```

- **Versioning.** `format` must be `"zir"` and `schema` must be 1, or the package is refused
  before anything else is parsed (`UnsupportedFormat`, `UnsupportedSchema`). Unknown *fields*
  are ignored, so later versions can add optional information. Anything a reader must
  understand goes in `requires`, and a reader refuses any capability it does not know.
  Changing the meaning of an existing field means a new schema number.
- **Provenance.** Upstream repo and commit, the license (Apache-2.0), a notice that says the
  package is modified and not endorsed by the publisher, what was changed, and the converter.
  By default the commit comes from `hf download`'s `.cache/huggingface/download/*.metadata`,
  but only if config.json and every weight file record the same commit. Otherwise the build
  needs `--revision`. Today's raw directory lacks metadata for `model-00002`, so it needs
  `--revision`. Upstream `LICENSE`/`NOTICE` files ship in `config` if the model directory has
  them. Today's raw directory has neither, so a package built from it carries only the SPDX id
  and the notice. Fetching the license text is a stage-3 job.
- **Entries.** `kind` is `file` (bytes as they are), `tensor`, or `q4zb`. Only `q4zb` may have
  more than one part. Names are unique across the package. File names are bare (no `/`, `\`
  or leading `.`) because install writes them as files.

### Codecs

| codec | bytes | used for |
|---|---|---|
| `raw` | the source dtype (`bf16 f16 f32 f64 i64 i32 u8`), row-major | embeddings, norms, conv, PLE tables (default), routers, vision, MTP |
| `q8r64` | per row: `cols` int8, then `cols/64` f16 scales, zero-padded to 16 bytes: `Gpu.q8RowBytes`, `gpu.quantRowQ8`, byte for byte | trunk matrices and lm_head (what `offload.zig` sends to VRAM as int8); PLE with `--ple-q8` |
| `q8g128` | per row: `cols` int8, then one f16 scale per 128 (last group may be short), unpadded: `rowq.zig` | PLE with `--ple-codec q8g128` |
| `q4g32` | per row: `ceil(cols/2)` bytes of nibbles (value i in byte i/2, even i low), then one f16 scale per 32; value = (nibble - 8) * scale: `rowq.zig` | PLE with `--ple-codec q4g32` |
| `q4zb` | the Q4ZB experts file (`bpx.zig`): 4096-byte header, then each layer's gate_up BP3 planes and scales and down Q4 data and scales | routed experts |

`exact: true` marks tensors that must never be requantized: the routers (`mlp.gate`) and the
shared-expert gate (`offload.zig`'s `exact()`). They are `raw`. A `q8r64` tensor needs
`cols % 64 == 0`; anything else falls back to `raw`. The `dtype` of a `q8r64` tensor is the
source dtype, for provenance. `q8g128` and `q4g32` take 2-D tensors of any width (they need
the capability of the same name); `--ple-codec` wins over `--ple-q8`.

### Components

`config` (config.json, generation_config.json, LICENSE, NOTICE), `tokenizer` (tokenizer.json,
tokenizer_config.json, chat_template.jinja), `embed`, `trunk`, `lm_head`, `ple` (n-gram tables),
`experts`, and the optional `mtp` and `vision`. Components never share a shard, so a client can
leave out `vision` or `mtp` and skip their shards. The raw BF16 routed experts are left out,
because Q4ZB replaces them (one canonical copy of the packed weights). Every checkpoint tensor
must map to a component, or the build stops.

## Validation (before any shard is used)

`manifest.parse` refuses a package unless all of these hold. Arithmetic is checked, and every
count has a fixed limit:

- format/schema known; every `requires` entry known; provenance has license, repo and revision;
- 1..65536 shards, each 1 byte..1 TiB, `sha256` exactly 64 lowercase hex digits, no duplicates;
- every part names an existing shard, `offset + bytes` fits it (no overflow), offsets are
  64-byte aligned, Q4ZB parts are whole pages (except the last one) at page offsets;
- no two parts overlap, and every shard is referenced (no stray payload);
- each tensor's byte count equals the count implied by its dtype, shape (1..8 dims, none zero)
  and codec;
- the Q4ZB shape forms a valid bitplane layout, its parts add up to `Layout.fileBytes()`, and
  the fingerprint is 16 hex digits;
- component names are known, appear once, have the right `optional` flag, are not empty, and
  none of the required ones is missing;
- `config` and `tokenizer` hold only files, `experts` holds exactly one `q4zb` entry, and every
  other component holds only tensors.

`zinc zir verify` also re-hashes every shard in 4 MiB reads (`MissingShard`, `ShardSize`,
`HashMismatch` are separate errors), then checks the Q4ZB header against the manifest. It
prints the manifest's SHA-256: in stage 3 that hash is what gets signed.

## Converter

`zir build` reads `config.json` and the safetensors headers. It does not build a model. It
checks every input before it creates the output directory: config, revision, each tensor's
component and storable shape, the experts header, and the tokenizer. A headers-only scan of
today's checkpoint found every tensor mapping to a component, with no scalar or zero-size
shapes. The
checkpoint is memory-mapped, and the pages behind each written tensor are dropped. The experts
file is copied in 4 MiB reads. Output goes through one 1 MiB buffer into `shards/.partial`,
hashed as it is written, then renamed to its hash. The manifest is written last
(`manifest.json.partial`, fsync, rename), so a package with a manifest is complete. Before
writing, the builder checks the Q4ZB header (shape against the config, fingerprint against the
checkpoint's experts using `xfile.fingerprint`'s sampling). It validates its own manifest with
the reader's rules before publishing it. Tensors are written in name order, so the output is
deterministic. Shards close at `--shard-mib` (default 1024), and the experts are cut into
pieces of that size.

## Sizes (from the checkpoint's headers, not from a built package)

| component | GiB |
|---|---|
| experts (Q4ZB, `experts-bp.q4x`) | 12.97 |
| PLE n-gram tables, bf16 / q8r64 / q8g128 / q4g32 | 38.15 / 21.46 / 19.37 / 10.73 |
| trunk (q8r64 + exact raw) | 1.76 |
| embed (bf16) | 0.95 |
| lm_head (q8r64) | 0.49 |
| vision (optional, bf16) | 0.83 |
| **text-only total**, PLE bf16 / q8r64 | **54.3 / 37.6** (58.3 / 40.4 GB) |
| **text-only total**, PLE q8g128 / q4g32 | **35.5 / 26.9** (38.1 / 28.9 GB) |

The PLE tables are most of the size. `q8r64` pads each 128-wide row to 144 bytes; `q8g128`
(130 bytes) does not. Only `q4g32` (72 bytes) meets the 25-35 GB goal. Relative RMS error on
4096 real PLE rows (near Gaussian, std 0.246): q8g128 0.65%, q4g32 8.1%; symmetric groups of
32 beat asymmetric groups of 64 at the same size (8.6%). Any PLE codec needs a quality gate
(KL against BF16 on the real model) before it ships, so they are opt-in and bf16 is the
default. Reading: `rowq.Table.init(codec, rows, cols, entry bytes)`, then `Ple.tables`.

## Relation to `.qpk`

ZIR replaces the experimental `.qpk` (`src/pack/qpk.zig`, `packer.zig`). The engine never
loaded `.qpk`. ZIR reuses the parts that were in use: `pack/safetensors.zig` (through
`Checkpoint`) and the Q4ZB layout. It does not copy `.qpk`'s descriptor code. With the stage-2
loader in, `zinc pack`/`inspect` and `src/pack/{qpk,packer}.zig` can be deleted.

## Stage 2: loading a package (built)

`--model DIR` of `gen`, `serve` and `kld` takes a package when `DIR/manifest.json` exists
(`cli/load.zig`). Code: `zir/stamp.zig`, `zir/mount.zig`.

1. **Stamp.** `zir verify` deletes `verified.stamp` first, so a failed verify leaves the
   package unloadable, and ends by writing it again (atomically): a version line
   (`zir-stamp 2`), the manifest's SHA-256, the installed components, and the hash, size and
   mtime of each shard they use. Loading renders the same text from the disk and compares.
   Missing (`NotVerified`), different or damaged (`StaleStamp`): refused, with "run `zinc zir
   verify DIR`". No shard is hashed on load. Version 1 stamps (no components line) are stale:
   packages verified before optional components need one more `zir verify`.
2. **Open.** `mount.open` parses and validates the manifest (unknown `requires` are refused
   there), checks `arch` and the stamp, and fills an ordinary `Checkpoint`. Shards are mapped
   read-only on first use. A tensor entry is a `Tensor` over its slice, so `Model.init`,
   `Vision.init` and `Mtp.init` work unchanged. File entries go to `Checkpoint.files`.
3. **q8r64.** `Mat.Enc.q8r64` is the GPU's int8 row layout. On the CPU, `row` decodes it (int8
   times the f16 scale per 64) and `matvec` has its own vectorized dot, for `--gpu off`,
   matrices that do not fit in VRAM and `--ple-q8` tables (`ple.zig` reads through `row`). On
   the GPU, `upload`, `uploadQ8` and `uploadQ8Many` copy the rows as they are. `offload` sends
   q8r64 up as int8, grouped, even when bf16 would fit.
4. **Experts.** One reserved range, each Q4ZB part mapped into it with `MAP_FIXED` (copied
   instead where pages are not 4 KiB), then the usual lock or copy to RAM and `bpx.attach`.
   The model's BF16 `gate_up`/`down` are empty, and `Model.experts_fp` holds the manifest's
   fingerprint. `xfile.fingerprint` returns it, so `attach`, `kld --ref` and the disk-cache
   key match the raw checkpoint's. `--experts FILE` still overrides. `--experts none` and the
   `~/.zinc/models/experts.q4x` default do not apply.
5. **Files.** config.json, tokenizer.json and generation_config.json come from the entries.
6. **Optional parts.** `vision` and `mtp` may be left out at build (`--no-vision`, no
   `--mtp`) or at install: delete all of a component's shards, then `zir verify
   --allow-missing-optional DIR`. Verify hashes only the shards of installed components and
   names the absent ones; the stamp lists the installed ones. Without the flag a missing shard
   is `MissingShard`, as before. A required component's missing shard is always `MissingShard`,
   and an optional one partly present is `PartialComponent`. The stamp also catches a shard
   that went missing or came back after the verify (`StaleStamp`). The mount skips absent
   components' entries, so their features are off: no vision tensors, and serve refuses
   images, as with a raw checkpoint without vision; no MTP tensors. `mount.present(ckpt,
   "vision"|"mtp")` tells, and `load.model` prints "the package has no ... component". MTP
   tensors that are installed load with the rest, but no command that takes a package uses
   them yet.
7. **Raw only.** `quant`, `calib`, `mtp-accept` and `kld --save` need the BF16 experts and
   refuse a package.

Tests (`zir/mount_test.zig`) widen the tiny model to 128, so `bpx.fill` makes real Q4ZB
experts, and package it with the builder. A package with every entry raw (`Options.q8 =
false`) gives the raw checkpoint's logits bit for bit. With q8r64 entries, the logits match
the raw model with those rows decoded to f32 (to 1e-4), on the CPU and on the GPU. The
GPU-resident decode step gives the same logits as the raw checkpoint uploaded as int8 (the
same bytes in VRAM). A changed package is refused until it is verified again. `zinc gen` runs
on the package.

PLE tables in a row codec (`q8g128`/`q4g32`, `--ple-codec`) load as `rowq` tables. The
mount puts each such entry's bytes in `Checkpoint.files` under `rowq.<codec>.<cols>/<name>`
(`ple.tableName`; a file entry's name never holds `/`), not in the tensor map. `Model.init`
finds them (`ple.findTable`), builds a `rowq.Table` per shard with the model's row width,
calls `randomAccess()` on each and sets `Ple.tables` (`Ple.shards` stays empty). The shape
checks are the same as for BF16 shards: every shard `row_dim` wide (the width is in the key,
since a 256-wide row has exactly twice the bytes of a 128-wide one; a table of another width
is `ShapeMismatch`) with the same row count, the offsets inside the table, and no layer
mixing tables and BF16 shards. Tested on the
widened tiny model with only the PLE encoded: the table bytes equal `ple.encodeTables` of
the raw shards, so the logits equal the raw model's with those tables bit for bit. Mean KL
against BF16 over the test tokens: q8g128 4.9e-5, q4g32 2.0e-3 (bounds 1e-4 and 3e-2, from
`ple_test.zig`).

A package built with stand-in vision (two shards) and MTP weights is checked step by step:
full verify and load; vision deleted (stale, refused without the flag, verified with it,
loads with vision absent and the same logits); MTP deleted too (through the CLI, and
`load.model` reports both absent); vision back (stale); half of it (stale, then
`PartialComponent`); all of it again (present after a verify); a PLE shard deleted (refused
with and without the flag).

Open: `kld` numbers for `--ple-q8` and for q8r64 against
bf16 on the real model are still to be measured. Found on the way: at width 128 the GPU expert
cache's 66-byte rows misalign `k_xc_mv`'s 8-byte loads. This does not affect the real model.

## Stage 3 (not built)

`zinc pull` of a package: choose a profile and components (leaving out `vision` or `mtp` is
built: the install verifies with `--allow-missing-optional`), show the bytes and the free space,
download shards by hash with resume, verify each shard before the rename, install atomically,
and verify a signature over the manifest hash (IR-08, IR-09). Fuzzing malformed manifests
(IR-09) also waits for stage 3. The unit tests cover each refusal path by hand.
