"""Reference output of the vision tower for `zinc vision-check`.

    python tools/golden/vision_ref.py MODEL_DIR OUT_DIR [GH GW]

Loads only model.visual.* (float32, ~3.5 GB of RAM) into transformers' Qwen4MoeVisionModel,
runs one random frame of GH x GW patches (in 2x2-merge-block order, the frame repeated over
the 2 temporal taps as an image is) and writes OUT_DIR/frame.bin ([N][3][16][16] f32) and
OUT_DIR/out.bin ([N/4][2048] f32).
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

model_dir, out_dir = sys.argv[1], sys.argv[2]
gh, gw = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (8, 12)
os.makedirs(out_dir, exist_ok=True)

vc = Qwen4MoeVisionConfig(**json.load(open(f"{model_dir}/config.json"))["vision_config"])
vc._attn_implementation = "eager"
model = Qwen4MoeVisionModel(vc).float().eval()

index = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
state = {}
for f in sorted({v for k, v in index.items() if k.startswith("model.visual.")}):
    with safe_open(f"{model_dir}/{f}", "pt") as fh:
        for k in fh.keys():
            if k.startswith("model.visual."):
                state[k[len("model.visual."):]] = fh.get_tensor(k).float()
model.load_state_dict(state, strict=True)

torch.manual_seed(0)
p = vc.patch_size
frame = torch.randn(gh * gw, 3, p, p) * 0.5
pixels = frame[:, :, None].expand(-1, -1, vc.temporal_patch_size, -1, -1).reshape(gh * gw, -1)
with torch.no_grad():
    out = model(pixels, grid_thw=torch.tensor([[1, gh, gw]])).pooler_output
frame.numpy().astype("float32").tofile(f"{out_dir}/frame.bin")
out.numpy().astype("float32").tofile(f"{out_dir}/out.bin")
print(f"grid {gh}x{gw}: out {tuple(out.shape)}, |out| max {out.abs().max():.4f}")
