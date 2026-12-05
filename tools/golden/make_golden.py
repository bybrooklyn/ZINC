"""Write the tiny golden fixture (src/testdata/qwen4_tiny) from the NumPy oracle.

Real checkpoint layout, with a config chosen to break hard-coded assumptions: irregular
layer pattern, unequal head counts/dims, a small indexer budget, EOS mid-sequence, and
every parameter random (default init zeroes several). Needs only numpy.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_ref as ref  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "src" / "testdata" / "qwen4_tiny"

TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "vocab_size": 320,
    "hidden_size": 48,
    "num_hidden_layers": 5,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "indexed_attention",
        "linear_attention",
        "indexed_attention",
    ],
    "hidden_act": "silu",
    "rms_norm_eps": 1e-06,
    "eos_token_id": 7,
    "bos_token_id": 7,
    # hyper-connections
    "hc_count": 4,
    "hc_lowrank": 12,
    # gated delta net
    "linear_conv_kernel_dim": 4,
    "linear_num_key_heads": 2,
    "linear_key_head_dim": 6,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 10,
    "output_gate_type": "sigmoid",
    # indexed attention
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
    "indexer_n_heads": 3,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 16,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    # MoE
    "num_experts": 8,
    "num_experts_per_tok": 3,
    "moe_intermediate_size": 20,
    "shared_expert_intermediate_size": 24,
    "norm_topk_prob": True,
    # PLE
    "ple_layer_ids": [2],
    "ple_embed_dim": 40,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 50,
    "make_ngram_vocab_size_divisible_by": 16,
    "split_ngram_parts": 16,
    "seed": 1234,
    "max_position_embeddings": 1048576,
    "tie_word_embeddings": False,
}

SEQ_LEN = 43
MIN_MARGIN = 2e-3


def bf16(rng, shape, std):
    """Random values that survive a BF16 round trip exactly."""
    return ref.f32_to_bf16((rng.standard_normal(shape) * std).astype(np.float32))


def build(seed: int):
    c = TEXT_CONFIG
    rng = np.random.default_rng(seed)
    H, hc = c["hidden_size"], c["hc_count"]
    H4 = H * hc
    t: dict[str, tuple[str, np.ndarray]] = {}

    def w(name, shape, std):
        t[name] = ("BF16", bf16(rng, shape, std))

    def lin(name, out_dim, in_dim, gain=1.0):
        w(name, (out_dim, in_dim), gain / np.sqrt(in_dim))

    def hyper(pre, combine=True):
        w(pre + "hc_norm.weight", (H4,), 0.3)
        lin(pre + "input_mix_weight_down.weight", c["hc_lowrank"], H4, 2.0)
        lin(pre + "input_mix_weight_up.weight", H4, c["hc_lowrank"], 2.0)
        if combine:
            lin(pre + "block_inject_weight.weight", hc, H4, 2.0)

    m = "model.language_model."
    w(m + "embed_tokens.weight", (c["vocab_size"], H), 1.0)
    lin("lm_head.weight", c["vocab_size"], H, 2.0)
    hyper(m + "hyper_connection_mixer.", combine=False)

    key_dim = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    value_dim = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    conv_dim = 2 * key_dim + value_dim
    nv = c["linear_num_value_heads"]
    q_dim = c["num_attention_heads"] * c["head_dim"]
    kv_dim = c["num_key_value_heads"] * c["head_dim"]
    idx_dim = (c["indexer_n_heads"] + c["indexer_kv_heads"]) * c["indexer_head_dim"]
    inter, sh_inter, n_exp = c["moe_intermediate_size"], c["shared_expert_intermediate_size"], c["num_experts"]

    for li, layer_type in enumerate(c["layer_types"]):
        L = f"{m}layers.{li}."
        hyper(L + "attn_hyper_connection.")
        hyper(L + "mlp_hyper_connection.")
        if layer_type == "linear_attention":
            a = L + "linear_attn."
            lin(a + "in_proj_qkv.weight", conv_dim, H, 1.5)
            lin(a + "in_proj_z.weight", value_dim, H, 1.5)
            lin(a + "in_proj_a.weight", nv, H, 1.5)
            lin(a + "in_proj_b.weight", nv, H, 1.5)
            w(a + "conv1d.weight", (conv_dim, 1, c["linear_conv_kernel_dim"]), 0.6)
            t[a + "A_log"] = ("BF16", ref.f32_to_bf16(rng.uniform(-3.0, 0.5, nv).astype(np.float32)))
            w(a + "dt_bias", (nv,), 1.0)
            t[a + "norm.weight"] = (
                "BF16",
                ref.f32_to_bf16((1.0 + 0.3 * rng.standard_normal(c["linear_value_head_dim"])).astype(np.float32)),
            )
            lin(a + "out_proj.weight", H, value_dim, 1.5)
        else:
            a = L + "self_attn."
            lin(a + "q_proj.weight", 2 * q_dim, H, 1.5)
            lin(a + "k_proj.weight", kv_dim, H, 1.5)
            lin(a + "v_proj.weight", kv_dim, H, 1.5)
            lin(a + "o_proj.weight", H, q_dim, 1.5)
            w(a + "q_norm.weight", (c["head_dim"],), 0.3)
            w(a + "k_norm.weight", (c["head_dim"],), 0.3)
            lin(a + "indexer.index_qk_proj.weight", idx_dim, H, 3.0)
            w(a + "indexer.q_layernorm.weight", (c["indexer_head_dim"],), 0.3)
            w(a + "indexer.k_layernorm.weight", (c["indexer_head_dim"],), 0.3)

        p = L + "mlp."
        lin(p + "gate.weight", n_exp, H, 4.0)
        w(p + "experts.gate_up_proj", (n_exp, 2 * inter, H), 1.5 / np.sqrt(H))
        w(p + "experts.down_proj", (n_exp, H, inter), 1.5 / np.sqrt(inter))
        lin(p + "shared_expert.gate_proj.weight", sh_inter, H, 1.5)
        lin(p + "shared_expert.up_proj.weight", sh_inter, H, 1.5)
        lin(p + "shared_expert.down_proj.weight", H, sh_inter, 1.5)
        lin(p + "shared_expert_gate.weight", 1, H, 2.0)

        if (li + 1) in c["ple_layer_ids"]:
            ple_index = c["ple_layer_ids"].index(li + 1)
            e = L + "ple."
            sizes, offsets, padded = ref.ple_head_tables(c, ple_index)
            heads = (c["ngram_size"] - 1) * c["heads_per_ngram"]
            head_dim = c["ple_embed_dim"] // heads
            parts = c["split_ngram_parts"]
            assert padded % parts == 0
            table = bf16(rng, (padded, head_dim), 1.0)
            rows = padded // parts
            for s in range(parts):
                t[f"{e}ple_embedding.ngram_embedding.shard_{s}.weight"] = ("BF16", table[s * rows : (s + 1) * rows])
            mult = ref.build_layer_multipliers(c["vocab_size"], c["ngram_size"], ple_index, c["seed"])
            t[e + "ple_embedding.layer_multipliers"] = ("I64", np.array(mult, dtype="<i8"))
            t[e + "ple_embedding.ngram_heads_vocab_sizes"] = ("I64", np.array(sizes, dtype="<i8"))
            t[e + "ple_embedding.ngram_heads_offsets"] = ("I64", np.array(offsets, dtype="<i8"))
            lin(e + "key_proj.weight", H4, c["ple_embed_dim"], 1.5)
            lin(e + "value_proj.weight", H, c["ple_embed_dim"], 1.5)
            w(e + "norm_key.weight", (H4,), 0.3)
            w(e + "norm_query.weight", (H4,), 0.3)
            w(e + "norm_conv.weight", (H4,), 0.3)
            w(e + "conv1d.weight", (H4, 1, c["ple_conv_kernel_size"]), 0.6)

    eos = c["eos_token_id"]
    tokens = rng.integers(0, c["vocab_size"], SEQ_LEN).tolist()
    # repeated n-grams (same table rows hit twice) and EOS in the middle, incl. two in a row
    tokens[12:15] = tokens[3:6]
    tokens[9] = eos
    tokens[10] = eos
    tokens[24] = eos
    tokens[30:33] = tokens[26:29]
    return t, tokens


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = None
    for seed in range(100, 4000):
        tensors, tokens = build(seed)
        path = OUT / "model.safetensors"
        ref.write_safetensors(path, tensors)
        model = ref.Qwen4Ref(TEXT_CONFIG, ref.read_safetensors(path))
        logits = model.forward(tokens)
        tr = model.trace
        # Every discrete choice (expert top-k, indexer group top-k, argmax) must be decided by a
        # margin far above float32 rounding, so the Zig engine has to agree on all of them.
        # (ReLU makes indexer scores tie at exactly 0 quite often; such seeds are skipped.)
        srt = np.sort(logits, -1)
        top1_margin = float((srt[:, -1] - srt[:, -2]).min())
        ok = np.isfinite(logits).all() and min(tr["router_margin"], tr["indexer_margin"], top1_margin) > MIN_MARGIN
        if ok:
            chosen = seed
            break
    if chosen is None:
        raise SystemExit("no seed gave clear top-k margins")

    (OUT / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForCausalLM"], "model_type": "qwen4_moe", "text_config": TEXT_CONFIG}, indent=2)
        + "\n"
    )
    hidden = np.stack(tr["hidden"])  # [L, T, 4H]
    logits.astype("<f4").tofile(OUT / "logits.f32")
    hidden.astype("<f4").tofile(OUT / "hidden.f32")
    golden = {
        "note": "generated by tools/golden/make_golden.py from the NumPy reference (tools/golden/qwen4_ref.py)",
        "seed": chosen,
        "tokens": tokens,
        "logits_shape": list(logits.shape),
        "hidden_shape": list(hidden.shape),
        "argmax": logits.argmax(-1).tolist(),
        "router_topk": np.stack(tr["router_topk"]).tolist(),
        "indexer_groups": {str(k): v.tolist() for k, v in tr["indexer_groups"].items()},
        "ple_ids": tr["ple_ids"].tolist(),
        "margins": {"router": tr["router_margin"], "indexer": tr["indexer_margin"], "top1": top1_margin},
    }
    (OUT / "golden.json").write_text(json.dumps(golden) + "\n")

    n_params = sum(int(np.prod(a.shape)) for _, a in tensors.values())
    print(f"seed={chosen} tensors={len(tensors)} params={n_params} seq={len(tokens)}")
    print(f"margins: router={tr['router_margin']:.4f} indexer={tr['indexer_margin']:.4f} top1={top1_margin:.4f}")
    print(f"logits: min={logits.min():.3f} max={logits.max():.3f} |hidden| max={np.abs(hidden).max():.3f}")
    for f in sorted(OUT.iterdir()):
        print(f"  {f.name:20s} {f.stat().st_size:8d} bytes")


if __name__ == "__main__":
    main()
