# 23 — ZIR, the downloadable model package (stage 1)

The audit's §6 (IR-01, IR-02, IR-03, IR-08, IR-09). Users download ready-to-run quantized files
instead of the 104 GiB BF16 checkpoint plus a `q4z quant` run. Stage 1 (built) is the format, a
converter and a verifier. Stage 2 is the engine loading a package. Stage 3 is download, signing
and publishing. Code: `src/zir/`, CLI `src/cli/zir.zig`.

```
q4z zir build --model DIR --experts FILE --out DIR [--mtp FILE] [--no-vision] [--ple-q8]
              [--ple-codec q8g128|q4g32] [--shard-mib N] [--repo ID] [--revision SHA]
q4z zir verify DIR
```

## Layout

```
pkg/manifest.json          the manifest (UTF-8 JSON, at most 16 MiB)
pkg/shards/<sha256 hex>    immutable shards; the file name is the SHA-256 of the file
```

All binary data is little-endian. A shard's name comes from its hash, never from a path in
the manifest, so a manifest cannot name a file outside `shards/`. Shards hold data only: no
code, scripts or pickles. `chat_template.jinja` is shipped for other clients. q4z does not
read it, because its chat format is built in (`src/tok/chat.zig`). `verify` ignores files in
`shards/` that the manifest does not list, such as leftovers from an interrupted build.

## Manifest (schema 1)

```json
{
 "format": "zir", "schema": 1, "arch": "qwen4_moe",
 "provenance": { "upstream_repo": "Qwen/Qwen4-35B-A3B", "upstream_revision": "<40 hex>",
   "license": "Apache-2.0", "notice": "...", "modified": "...", "converter": "q4z zir build" },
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

`q4z zir verify` also re-hashes every shard in 4 MiB reads (`MissingShard`, `ShardSize`,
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
`Checkpoint`) and the Q4ZB layout. It does not copy `.qpk`'s descriptor code. Once the stage-2
loader lands, `q4z pack`/`inspect` and `src/pack/{qpk,packer}.zig` can be deleted.

## Stage 2: what the loader needs

1. **Open.** `zir.verify.open` parses and validates. Check `requires` and `arch` against what
   the engine supports.
2. **Hash policy.** Hashing about 40 GB on every start is too slow. Verify once, at install
   (and after every download), then write a stamp: the manifest's SHA-256 plus each shard's
   size and mtime. On load, check the stamp. Run a full verify only on request or when the
   stamp does not match.
3. **Map.** mmap each needed shard read-only, and give out the slice `[offset, offset+bytes)`
   of each part. Alignment is guaranteed (64 for tensors, a page for Q4ZB parts).
4. **Checkpoint shim.** Give `Model.init` a `Checkpoint`-like lookup by tensor name over the
   ZIR entries. `raw` entries are ordinary `Mat`s. A `q8r64` entry needs a new `Mat.Enc.q8r64`
   (row decode on the CPU: int8 times the f16 scale per 64) for CPU fallback and for matrices
   that do not fit in VRAM, because no bf16 trunk exists on the host any more.
5. **Upload.** `offload.zig` with a q8r64 `Mat` copies the rows straight to VRAM: the bytes
   already match `uploadQ8` (`q8RowBytes` stride). Grouped uploads (`uploadQ8Many`) can
   concatenate the rows.
6. **Experts.** Map the Q4ZB parts so they sit back to back in one reserved address range
   (`MAP_FIXED` per part, where every part except the last is a page multiple), then call
   `bpx.attach`. `attach` today compares the header fingerprint against the raw BF16 experts,
   which a package does not have. Add an entry point that trusts the verified manifest's
   fingerprint instead. The model must not need `gate_up`/`down` BF16 tensors when experts
   come from Q4ZB.
7. **PLE.** `ple.zig` reads rows from bf16 `shards`, or from `tables` (`rowq.Table` per
   shard) when set: a `q8g128`/`q4g32` entry becomes `rowq.Table.init(codec, rows, cols,
   bytes)` and `shards` may stay empty. A `q8r64` PLE entry (`--ple-q8`) still needs a decode.
8. **Tokenizer.** Read `tokenizer.json` (and the chat template) from the entry bytes, not from
   a directory path.
9. **MTP and vision.** Optional components. When they are missing, the engine turns the
   feature off instead of failing. MTP comes from `pull --mtp`'s `mtp.safetensors` (`--mtp`
   at build).
10. **CLI.** `--model` accepts a package directory (one that holds `manifest.json`).

## Stage 3 (not built)

`q4z pull` of a package: choose a profile and components, show the bytes and the free space,
download shards by hash with resume, verify each shard before the rename, install atomically,
and verify a signature over the manifest hash (IR-08, IR-09). Fuzzing malformed manifests
(IR-09) also waits for stage 3. The unit tests cover each refusal path by hand.
