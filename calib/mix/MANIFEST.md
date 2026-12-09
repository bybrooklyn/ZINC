# Balanced calibration mix

Calibration text for re-quantizing Zinc's routed experts (`scripts/recal.sh`). Not embedded in the
binary and not the default: `src/cli/calib.txt` stays until the mix is measured on the real model.

Why: `zn quant` keeps the first `--tokens` (16384) tokens of the `--text` files, and the first 16384
tokens of `calib.txt` are Zinc's design docs only (no Zig, no prose, no chat, no math).

## Files (tokens with Qwen4's tokenizer; `--text FILE:W` shares of `--tokens`)

| file | tokens | W | contents |
|---|---|---|---|
| prose.txt | 8188 | 3 | Wikipedia (4643), Gutenberg fiction (2114), Wikinews (1431), rotated |
| chat.txt | 8215 | 3 | UltraChat multi-turn, Qwen4 chat template, `<think></think>` |
| code.txt | 10185 | 4 | Zig 2128, Python 1421, Rust 1115, TS 921, shell 885, JS 813, SQL 765, Go 750, C++ 694, C 693 |
| math.txt | 5066 | 2 | MATH worked solutions (2303), one OpenR1 reasoning trace in `<think>` (2763) |
| tools.txt | 5271 | 2 | Glaive function calls rendered in the checkpoint's `<tool_call>` format |
| multi.txt | 3274 | 1 | Wikipedia in de, es, fr, it, ja, pt, ru, zh |

Each file rotates its sub-types (by relative position), so any prefix is mixed. With `--tokens 16384`
and these weights each file holds at least twice its share (room for `--balance 2`).

## Sources and licences (per segment: `manifest.tsv`)

Wikipedia and Wikinews extracts at pinned revisions (CC BY-SA 4.0, CC BY 2.5; url = attribution);
Project Gutenberg (public domain); code at pinned commits (MIT, Apache-2.0, BSD-2/3, MIT OR
Unlicense; licence headers cut); UltraChat 200k (MIT); MATH via EleutherAI/hendrycks_math (MIT);
OpenR1-Math-220k (Apache-2.0); glaive-function-calling-v2 (Apache-2.0). None of the held-out KL
sources (wikitext-2, OASST, GSM8K, Hermes function calling, click) is used.

Rebuild: `tools/calib/mix_fetch.py DIR` then `tools/calib/mix_build.py DIR TOKENIZER_JSON calib/mix`.
Chat rendering is tested byte for byte against `tools/gate/tools.txt` (`tools/calib/test_mixfmt.py`).

## Contamination

13-gram check (`src/eval/ngram.zig`'s rule): `tools/calib/mix_check.py`, and a unit test in ngram.zig.
Against tools/gate/*.txt, evals/**/*.jsonl, docs/04, `~/.zinc/evals/kl/*.txt`, GSM8K test, BFCL,
HumanEval+, LCB: 0 shared, except the tool-call preamble (the template's own text), 36 with
gate/tools.txt and 1 with kl/tools.txt; with the preambles removed, 0.

## Limits

Only the OpenR1 trace has real reasoning in `<think>` (R1-style, not Qwen4's own); chat and tool
turns use `<think></think>`. Tool replies are Glaive's, short. A model-written set is `zn calib-gen`'s job.
