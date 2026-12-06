"""NumPy port of the Qwen4-MoE text forward pass, used as the test oracle.

Ported from transformers `modeling_qwen4_moe.py` @ fbdb715c. Whole-sequence form, one
sequence, no padding, float64. Not yet cross-checked against real transformers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ple_hash import build_layer_multipliers, ple_head_tables  # noqa: F401  (re-exported)
from ref_ops import apply_rope, causal_conv1d, rms_norm, rope_cos_sin, sigmoid, silu, softplus
from st_io import f32_to_bf16, read_safetensors, write_safetensors  # noqa: F401  (re-exported)


class Qwen4Ref:
    def __init__(self, cfg: dict, params: dict[str, np.ndarray]):
        self.c = cfg
        self.p = dict(params)
        self.trace: dict = {"router_topk": [], "indexer_groups": {}, "hidden": []}
        self._merge_ngram_shards()

    def _merge_ngram_shards(self):
        """Loading concatenates `ngram_embedding.shard_i.weight` on dim 0 in shard order."""
        prefixes = {}
        for name in list(self.p):
            if ".ngram_embedding.shard_" in name:
                pre, rest = name.split(".ngram_embedding.shard_")
                prefixes.setdefault(pre, {})[int(rest.split(".")[0])] = self.p.pop(name)
        for pre, shards in prefixes.items():
            self.p[pre + ".ngram_embedding.weight"] = np.concatenate([shards[i] for i in range(len(shards))], 0)

    # ---- hyper-connections
    def gated_residual(self, pre, x, combine=True):
        c, p = self.c, self.p
        H, hc = c["hidden_size"], c["hc_count"]
        T = x.shape[0]
        normed = rms_norm(x, p[pre + "hc_norm.weight"], c["rms_norm_eps"], group=H)
        mix = silu(normed @ p[pre + "input_mix_weight_down.weight"].T / hc)
        mix = sigmoid(mix @ p[pre + "input_mix_weight_up.weight"].T)
        mixed = (mix.reshape(T, hc, H) * normed.reshape(T, hc, H)).mean(axis=-2)
        if not combine:
            return mixed
        inj = 2.0 * sigmoid(normed @ p[pre + "block_inject_weight.weight"].T / hc)
        return mixed, x, inj

    @staticmethod
    def inject(hyper_input, block_out, inj):
        T = block_out.shape[0]
        return hyper_input + (block_out[:, None, :] * inj[:, :, None]).reshape(T, -1)

    # ---- PLE
    def _shift_right_ignore_eos(self, token_ids, shift, eos):
        if shift == 0:
            return token_ids
        n = token_ids.shape[0]
        positions = np.arange(n)
        eos_positions = np.where(token_ids == eos, positions, -1)
        previous_eos_inclusive = np.maximum.accumulate(eos_positions)
        previous_eos = np.concatenate([[-1], previous_eos_inclusive[:-1]])
        segment_start = previous_eos + 1
        position_in_segment = positions - segment_start
        source_positions = positions - shift
        shifted = token_ids[np.clip(source_positions, 0, None)]
        valid = (position_in_segment >= shift) & (source_positions >= 0)
        return np.where(valid, shifted, eos)

    def ple_ngram_ids(self, pre, tokens):
        c, p = self.c, self.p
        eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
        ctx = c["ngram_size"] - 1
        hist = np.concatenate([np.full(ctx, eos, dtype=np.int64), np.asarray(tokens, dtype=np.int64)])
        shifted = [self._shift_right_ignore_eos(hist, s, eos) for s in range(c["ngram_size"])]
        mult = [int(v) for v in p[pre + "ple_embedding.layer_multipliers"]]
        sizes = [int(v) for v in p[pre + "ple_embedding.ngram_heads_vocab_sizes"]]
        offs = [int(v) for v in p[pre + "ple_embedding.ngram_heads_offsets"]]
        hpn = c["heads_per_ngram"]
        ids = np.zeros((len(hist), ctx * hpn), dtype=np.int64)
        for t in range(len(hist)):
            col = 0
            for ngram in range(2, c["ngram_size"] + 1):
                start = (ngram - 2) * hpn
                mixed = int(shifted[0][t]) * mult[0]
                for position in range(1, ngram):
                    mixed ^= int(shifted[position][t]) * mult[position]
                assert 0 <= mixed < (1 << 63), "int64 wraparound would change torch.remainder"
                for h in range(hpn):
                    ids[t, col] = mixed % sizes[start + h] + offs[start + h]
                    col += 1
        return ids[-len(tokens) :]

    def ple(self, li, hidden, tokens):
        c, p = self.c, self.p
        pre = f"model.language_model.layers.{li}.ple."
        H, hc, eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        T = hidden.shape[0]
        ids = self.ple_ngram_ids(pre, tokens)
        self.trace["ple_ids"] = ids
        emb = p[pre + "ple_embedding.ngram_embedding.weight"][ids].reshape(T, -1)
        key_normed = rms_norm(emb @ p[pre + "key_proj.weight"].T, p[pre + "norm_key.weight"], eps, group=H)
        key_normed = key_normed.reshape(T, hc, H)
        value = emb @ p[pre + "value_proj.weight"].T
        query_normed = rms_norm(hidden, p[pre + "norm_query.weight"], eps, group=H).reshape(T, hc, H)
        gate = (key_normed * query_normed).sum(-1, keepdims=True) / math.sqrt(H)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gated_value = sigmoid(gate) * value[:, None, :]
        gated_flat = gated_value.reshape(T, hc * H)
        gated_normed = rms_norm(gated_flat, p[pre + "norm_conv.weight"], eps, group=H)
        conv = silu(causal_conv1d(gated_normed, p[pre + "conv1d.weight"][:, 0, :], dilation=c["ngram_size"]))
        return gated_flat + conv

    # ---- gated delta net
    def gdn(self, li, x):
        c, p = self.c, self.p
        pre = f"model.language_model.layers.{li}.linear_attn."
        nk, dk = c["linear_num_key_heads"], c["linear_key_head_dim"]
        nv, dv = c["linear_num_value_heads"], c["linear_value_head_dim"]
        key_dim, value_dim = nk * dk, nv * dv
        T = x.shape[0]

        mixed = x @ p[pre + "in_proj_qkv.weight"].T
        mixed = silu(causal_conv1d(mixed, p[pre + "conv1d.weight"][:, 0, :]))
        q = mixed[:, :key_dim].reshape(T, nk, dk)
        k = mixed[:, key_dim : 2 * key_dim].reshape(T, nk, dk)
        v = mixed[:, 2 * key_dim :].reshape(T, nv, dv)
        z = (x @ p[pre + "in_proj_z.weight"].T).reshape(T, nv, dv)
        beta = sigmoid(x @ p[pre + "in_proj_b.weight"].T)
        g = -np.exp(p[pre + "A_log"]) * softplus(x @ p[pre + "in_proj_a.weight"].T + p[pre + "dt_bias"])

        # torch_recurrent_gated_delta_rule
        rep = nv // nk
        q = np.repeat(q, rep, axis=1)
        k = np.repeat(k, rep, axis=1)
        q = q * (1.0 / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6))
        k = k * (1.0 / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6))
        q = q / (dk**0.5)
        state = np.zeros((nv, dk, dv))
        out = np.zeros((T, nv, dv))
        for i in range(T):
            state = state * np.exp(g[i])[:, None, None]
            kv_mem = (state * k[i][:, :, None]).sum(-2)
            delta = (v[i] - kv_mem) * beta[i][:, None]
            state = state + k[i][:, :, None] * delta[:, None, :]
            out[i] = (state * q[i][:, :, None]).sum(-2)

        # Qwen4MoeTextRMSNormGated: weight * norm(x) * act(gate)
        act = c.get("output_gate_type") or c["hidden_act"]
        gate_fn = {"sigmoid": sigmoid, "silu": silu}[act]
        normed = out * (1.0 / np.sqrt((out**2).mean(-1, keepdims=True) + c["rms_norm_eps"]))
        normed = p[pre + "norm.weight"] * normed * gate_fn(z)
        return normed.reshape(T, value_dim) @ p[pre + "out_proj.weight"].T

    # ---- indexed attention
    def indexer_select(self, li, x, cos, sin):
        """Returns a [T, T] boolean visibility mask, built the way the reference does."""
        c, p = self.c, self.p
        pre = f"model.language_model.layers.{li}.self_attn.indexer."
        nh, nkv, D = c["indexer_n_heads"], c["indexer_kv_heads"], c["indexer_head_dim"]
        gs, budget = c["indexer_compress_ratio"], c["indexer_budget"]
        eps = c["rms_norm_eps"]
        T = x.shape[0]
        assert nkv == 1

        qk = x @ p[pre + "index_qk_proj.weight"].T
        q = rms_norm(qk[:, : nh * D].reshape(T, nh, D), p[pre + "q_layernorm.weight"], eps)
        q = apply_rope(q, cos[:, None, :], sin[:, None, :])
        k_raw = qk[:, nh * D :]

        n_groups = (T + gs - 1) // gs
        padded = np.zeros((n_groups * gs, D))
        padded[:T] = k_raw
        k_mean = padded.reshape(n_groups, gs, D).mean(1)
        k_grp = rms_norm(k_mean, p[pre + "k_layernorm.weight"], eps)
        k_grp = apply_rope(k_grp, cos[::gs][:n_groups], sin[::gs][:n_groups])

        scores = np.einsum("thd,gd->thg", q, k_grp)
        scores = np.maximum(scores, 0.0).sum(1) / math.sqrt(D)  # [T, n_groups]

        mask = np.zeros((T, T), dtype=bool)
        group_budget = budget // gs
        picked = np.full((T, group_budget), -1, dtype=np.int64)
        margin = math.inf
        for t in range(T):
            count = t + 1
            complete = count // gs
            cand = scores[t, :complete]
            order = np.argsort(-cand, kind="stable")
            sel = order[:group_budget]
            if complete > group_budget:
                margin = min(margin, cand[order[group_budget - 1]] - cand[order[group_budget]])
            picked[t, : len(sel)] = np.sort(sel)
            for g_ in sel:
                mask[t, g_ * gs : g_ * gs + gs] = True
            mask[t, complete * gs : count] = True  # unfinished tail, outside the budget
        self.trace["indexer_groups"][li] = picked
        self.trace["indexer_margin"] = min(self.trace.get("indexer_margin", math.inf), margin)
        return mask

    def attention(self, li, x, cos, sin):
        c, p = self.c, self.p
        pre = f"model.language_model.layers.{li}.self_attn."
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        eps = c["rms_norm_eps"]
        T = x.shape[0]

        qg = (x @ p[pre + "q_proj.weight"].T).reshape(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = rms_norm(q, p[pre + "q_norm.weight"], eps)
        k = rms_norm((x @ p[pre + "k_proj.weight"].T).reshape(T, nkv, hd), p[pre + "k_norm.weight"], eps)
        v = (x @ p[pre + "v_proj.weight"].T).reshape(T, nkv, hd)
        q = apply_rope(q, cos[:, None, :], sin[:, None, :])
        k = apply_rope(k, cos[:, None, :], sin[:, None, :])

        visible = self.indexer_select(li, x, cos, sin)

        rep = nh // nkv
        k_full = np.repeat(k, rep, axis=1)  # repeat_kv: head h uses kv head h // rep
        v_full = np.repeat(v, rep, axis=1)
        w = np.einsum("qhd,khd->hqk", q, k_full) * hd**-0.5
        w = np.where(visible[None], w, -np.inf)
        w = w - w.max(-1, keepdims=True)
        w = np.exp(w)
        w = w / w.sum(-1, keepdims=True)
        out = np.einsum("hqk,khd->qhd", w, v_full).reshape(T, nh * hd)
        out = out * sigmoid(gate)
        return out @ p[pre + "o_proj.weight"].T

    # ---- MoE
    def moe(self, li, x):
        c, p = self.c, self.p
        pre = f"model.language_model.layers.{li}.mlp."
        T, H = x.shape
        inter, top_k = c["moe_intermediate_size"], c["num_experts_per_tok"]

        sh = silu(x @ p[pre + "shared_expert.gate_proj.weight"].T) * (x @ p[pre + "shared_expert.up_proj.weight"].T)
        shared = sh @ p[pre + "shared_expert.down_proj.weight"].T

        logits = x @ p[pre + "gate.weight"].T
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs = probs / probs.sum(-1, keepdims=True)
        order = np.argsort(-probs, axis=-1, kind="stable")
        top_idx = order[:, :top_k]
        top_val = np.take_along_axis(probs, top_idx, -1)
        if c["norm_topk_prob"]:
            top_val = top_val / top_val.sum(-1, keepdims=True)
        srt = np.take_along_axis(logits, order, -1)
        self.trace["router_margin"] = min(
            self.trace.get("router_margin", math.inf), float((srt[:, top_k - 1] - srt[:, top_k]).min())
        )
        self.trace["router_topk"].append(np.sort(top_idx, -1))

        gu, dn = p[pre + "experts.gate_up_proj"], p[pre + "experts.down_proj"]
        out = np.zeros((T, H))
        for t in range(T):
            for j in range(top_k):
                e = top_idx[t, j]
                gate_up = gu[e] @ x[t]
                h = silu(gate_up[:inter]) * gate_up[inter:]
                out[t] += top_val[t, j] * (dn[e] @ h)

        shared = sigmoid(x @ p[pre + "shared_expert_gate.weight"].T) * shared
        return out + shared

    # ---- full forward
    def forward(self, tokens):
        c, p = self.c, self.p
        tokens = np.asarray(tokens, dtype=np.int64)
        T = len(tokens)
        hc = c["hc_count"]
        rot = int(c["head_dim"] * c["rope_parameters"].get("partial_rotary_factor", 1.0))
        cos, sin = rope_cos_sin(np.arange(T), rot, c["rope_parameters"]["rope_theta"])

        hidden = np.tile(p["model.language_model.embed_tokens.weight"][tokens], (1, hc))
        self.trace["hidden"] = []
        for li, layer_type in enumerate(c["layer_types"][: c["num_hidden_layers"]]):
            pre = f"model.language_model.layers.{li}."
            if (li + 1) in (c.get("ple_layer_ids") or []):
                hidden = hidden + self.ple(li, hidden, tokens)

            x, hyper_input, inj = self.gated_residual(pre + "attn_hyper_connection.", hidden)
            if layer_type == "linear_attention":
                x = self.gdn(li, x)
            else:
                x = self.attention(li, x, cos, sin)
            hidden = self.inject(hyper_input, x, inj)

            x, hyper_input, inj = self.gated_residual(pre + "mlp_hyper_connection.", hidden)
            x = self.moe(li, x)
            hidden = self.inject(hyper_input, x, inj)
            self.trace["hidden"].append(hidden.copy())

        final = self.gated_residual("model.language_model.hyper_connection_mixer.", hidden, combine=False)
        self.trace["final"] = final
        return final @ p["lm_head.weight"].T


def load(model_dir: Path) -> Qwen4Ref:
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    params = {}
    for f in sorted(model_dir.glob("*.safetensors")):
        params.update(read_safetensors(f))
    return Qwen4Ref(cfg, params)
