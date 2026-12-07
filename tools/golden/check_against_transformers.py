"""Check the NumPy oracle (and so the Zig engine) against real transformers.

    uv venv .venv --python 3.12
    uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python .venv/bin/python safetensors numpy \\
        "transformers @ git+https://github.com/huggingface/transformers@fbdb715c41eba47b8e507e3688f55a375be27b0e"
    .venv/bin/python tools/golden/check_against_transformers.py

Last run 2026-12-06 (torch 2.15 CPU, that transformers commit): all match, max diff ~1e-5.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

sys.path.insert(0, str(Path(__file__).parent))
import qwen4_ref as ref  # noqa: E402

D = Path(__file__).resolve().parents[2] / "src" / "testdata" / "qwen4_tiny"
TOL = 2e-3


def state_dict():
    """Fixture tensors under the names Qwen4MoeForCausalLM expects, n-gram shards merged."""
    sd, shards = {}, {}
    for name, arr in ref.read_safetensors(D / "model.safetensors").items():
        name = name.replace("model.language_model.", "model.")
        if ".ngram_embedding.shard_" in name:
            pre, rest = name.split(".ngram_embedding.shard_")
            shards.setdefault(pre, {})[int(rest.split(".")[0])] = arr
            continue
        sd[name] = torch.tensor(arr, dtype=torch.long if arr.dtype == np.int64 else torch.float32)
    for pre, parts in shards.items():
        full = np.concatenate([parts[i] for i in range(len(parts))], 0)
        sd[pre + ".ngram_embedding.weight"] = torch.tensor(full, dtype=torch.float32)
    return sd


def report(what, got, want):
    err = float(np.abs(got - want).max())
    print(f"{'ok  ' if err < TOL else 'FAIL'} {what}: max abs diff {err:.2e}")
    return err < TOL


def main():
    cfg = json.loads((D / "config.json").read_text())["text_config"]
    cfg.pop("model_type", None)
    model = Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**cfg)).float().eval()
    print(model.load_state_dict(state_dict(), strict=True))

    gold = json.loads((D / "golden.json").read_text())
    tokens = gold["tokens"]
    T, V = gold["logits_shape"]
    want_logits = np.fromfile(D / "logits.f32", dtype="<f4").reshape(T, V)
    want_hidden = np.fromfile(D / "hidden.f32", dtype="<f4").reshape(gold["hidden_shape"])
    ids = torch.tensor([tokens])
    ok = True

    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
        ok &= report("logits, whole sequence", out.logits[0].numpy(), want_logits)
        hs = out.hidden_states[-want_hidden.shape[0] :]
        for li, h in enumerate(hs):
            if h[0].shape != want_hidden[li].shape:
                # transformers hands back the last layer already mixed down from the
                # streams; the logits check above covers it
                print(f"skip hidden after layer {li}: transformers gives {tuple(h[0].shape)}, the streams are {want_hidden[li].shape}")
                continue
            ok &= report(f"hidden after layer {li}", h[0].numpy(), want_hidden[li])

        cache, rows = None, []
        for t in tokens:
            step = model(input_ids=torch.tensor([[t]]), cache=cache, use_cache=True)
            cache = getattr(step, "cache", None) or step.past_key_values
            rows.append(step.logits[0, -1].numpy())
        ok &= report("logits, token by token with cache", np.stack(rows), want_logits)

    print("ALL MATCH" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
