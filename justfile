# ZInC tasks. `just` lists them. Recipes marked (real model) map the 112 GB checkpoint.

data_dir := if path_exists(home_directory() / ".zinc") == "true" { home_directory() / ".zinc" } else if path_exists(home_directory() / ".q4z") == "true" { home_directory() / ".q4z" } else { home_directory() / ".zinc" }

model := env("ZINC_MODEL", data_dir / "models/raw")
experts := env("ZINC_EXPERTS", data_dir / "models/experts.q4x")
ref := env("ZINC_REF", data_dir / "ref.logits")
imatrix := env("ZINC_IMATRIX", data_dir / "imatrix.cal")
gate_refs := env("ZINC_GATE_REFS", data_dir / "gate")
bin := "./zig-out/bin/zn"

default:
    @just --list

# release build
build:
    zig build --release=fast

# unit, oracle, golden and GPU tests (tiny model, ~200 MB)
test:
    zig build test --release=fast --summary all

# debug tests (bounds checks on)
test-debug:
    zig build test --summary all

# compile tests and binary without running
check:
    zig build check

# format the sources
fmt:
    zig fmt src build.zig gui/src

# fail if anything is not formatted
fmt-check:
    zig fmt --check src build.zig gui/src

# rebuild src/gpu/matvec.ptx from matvec.cu
ptx:
    NVCC="${NVCC:-/opt/cuda/bin/nvcc}" zig build ptx

# desktop GUI
gui:
    cd gui && zig build run

# everything before a push
ci: fmt-check check test

# (real model) one chat reply; pass extra flags after the message
gen msg="What is 17 * 3?" *flags: build
    {{bin}} gen --model {{model}} --user "{{msg}}" {{flags}}

# (real model) API server on :8080
serve *flags: build
    {{bin}} serve --model {{model}} {{flags}}

# (real model) serve with the experts file named explicitly (serve uses experts.q4x by default)
serve-q *flags: build
    {{bin}} serve --model {{model}} --experts {{experts}} {{flags}}

# (real model) GPU vs CPU on the same prompt
speed msg="What is 17 * 3?": build
    {{bin}} gen --model {{model}} --user "{{msg}}" --gpu off
    {{bin}} gen --model {{model}} --user "{{msg}}" --gpu 0

# (real model) weight error of each format on one layer (~200 MiB read)
measure layer="10": build
    {{bin}} quant --model {{model}} --measure {{layer}}

# (real model) expert input statistics for quant; never calibrate on the KL text
calib +texts: build
    {{bin}} calib --model {{model}} --out {{imatrix}} {{prepend("--text ", texts)}}

# (real model) write the bitplane experts file; reads 60 GiB, writes 13 GiB (uses the imatrix if present)
quant: build
    mkdir -p "{{parent_directory(experts)}}"
    {{bin}} quant --bitplane --model {{model}} --out {{experts}} {{ if path_exists(imatrix) == "true" { "--imatrix " + imatrix } else { "" } }}

# (real model) save the original weights' logits over a text (1 MB a token)
kld-ref text="docs/04-quality-pipeline.md" tokens="256": build
    {{bin}} kld --model {{model}} --text {{text}} --save {{ref}} --tokens {{tokens}}

# (real model) KL of the experts file against the saved reference
kld: build
    {{bin}} kld --model {{model}} --experts {{experts}} --ref {{ref}}

# Maps the 112 GB checkpoint with BF16 experts (needs RAM to cache most of it, else slow);
# ~1 MB a token on disk, 4 sets x 512 tokens ~2 GB. Held out: never pass them to `just calib`.
# (real model) BF16 gate references, one per tools/gate/*.txt
gate-refs tokens="512": build
    mkdir -p {{gate_refs}}
    for t in tools/gate/*.txt; do {{bin}} kld --model {{model}} --text $t --save {{gate_refs}}/$(basename $t .txt).logits --tokens {{tokens}} || exit 1; done

# (real model) the quality gate on the experts file; exit 3 on a hard fail (docs/04)
gate: build
    #!/usr/bin/env bash
    set -o pipefail
    {{bin}} gate --model {{model}} --experts {{experts}} --refs {{gate_refs}} --thresholds tools/gate/thresholds.json --json {{gate_refs}}/report.json | tee {{gate_refs}}/report.txt

# (real model) long-context check: a fact hidden at DEPTH (0-1) in CHARS of text (~4 chars a token)
needle chars="40000" depth="0.5": build
    python3 tools/needle.py {{chars}} {{depth}} > /tmp/zinc-needle.txt
    {{bin}} gen --model {{model}} --user "$(cat /tmp/zinc-needle.txt)" --max-tokens 400 | tail -8

# launch a coding agent against a running server (claude, codex, pi, hermes)
agent name="claude": build
    {{bin}} {{name}}
