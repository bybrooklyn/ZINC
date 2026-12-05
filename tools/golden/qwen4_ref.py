"""NumPy port of the Qwen4-MoE text forward pass, used as the test oracle.

Ported from transformers `modeling_qwen4_moe.py` @ fbdb715c. Whole-sequence form, one
sequence, no padding, float64. Not yet cross-checked against real transformers.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- safetensors


def bf16_to_f64(raw: np.ndarray) -> np.ndarray:
    """uint16 bfloat16 -> float64 (exact)."""
    return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> uint16 bfloat16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    rounding = 0x7FFF + ((u >> 16) & 1)
    return ((u + rounding) >> 16).astype(np.uint16)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    (n,) = struct.unpack("<Q", data[:8])
    header = json.loads(data[8 : 8 + n])
    header.pop("__metadata__", None)
    base = 8 + n
    out = {}
    for name, meta in header.items():
        a, b = meta["data_offsets"]
        raw = data[base + a : base + b]
        shape = meta["shape"]
        if meta["dtype"] == "BF16":
            arr = bf16_to_f64(np.frombuffer(raw, dtype="<u2")).reshape(shape)
        elif meta["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype="<f4").astype(np.float64).reshape(shape)
        elif meta["dtype"] == "I64":
            arr = np.frombuffer(raw, dtype="<i8").reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {meta['dtype']} for {name}")
        out[name] = arr
    return out


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """tensors: name -> (dtype, array). BF16 arrays are given as uint16."""
    header = {}
    blobs = []
    off = 0
    for name, (dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    header["__metadata__"] = {"format": "pt"}
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


# --------------------------------------------------------------------------- PLE hashing

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def ple_head_tables(cfg: dict, ple_layer_index: int) -> tuple[list[int], list[int], int]:
    """Returns (head_vocab_sizes, head_offsets, padded_vocab_size)."""
    ngram_heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    sizes, offsets, total = [], [], 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = find_nth_prime_after(cfg["ngram_vocab_size_base"] - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    div = cfg["make_ngram_vocab_size_divisible_by"]
    padded = math.ceil(total / div) * div
    return sizes, offsets, padded


# --------------------------------------------------------------------------- building blocks


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.logaddexp(0.0, x)


def rms_norm(x, w, eps, group=None):
    """Qwen4MoeTextRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), optionally per group."""
    shp = x.shape
    if group is not None:
        xg = x.reshape(*shp[:-1], -1, group)
        out = (xg * (1.0 / np.sqrt((xg**2).mean(-1, keepdims=True) + eps))).reshape(shp)
    else:
        out = x * (1.0 / np.sqrt((x**2).mean(-1, keepdims=True) + eps))
    return out * (1.0 + w)


def causal_conv1d(x, w, dilation=1):
    """Depthwise causal conv: out[t] = sum_k w[k] * x[t - (K-1-k)*d]. x [T, C], w [C, K]."""
    T, C = x.shape
    K = w.shape[1]
    out = np.zeros_like(x)
    for k in range(K):
        shift = (K - 1 - k) * dilation
        if shift >= T:
            continue
        out[shift:] += w[None, :, k] * x[: T - shift]
    return out


def rope_cos_sin(positions, rot_dim, theta):
    inv_freq = 1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim))
    freqs = np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]
    # text only: the three M-RoPE components are equal, so this is plain RoPE
    return np.concatenate([np.cos(freqs)] * 2, -1), np.concatenate([np.sin(freqs)] * 2, -1)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    """x [..., D]; cos/sin broadcastable [..., rot]. Rotates only the first rot dims."""
    rot = cos.shape[-1]
    xr = x[..., :rot] * cos + rotate_half(x[..., :rot]) * sin
    return np.concatenate([xr, x[..., rot:]], -1)


# --------------------------------------------------------------------------- model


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
