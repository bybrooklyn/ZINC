#!/bin/sh
# Per-layer expert formats on the real model. Usage: tools/alloc.sh MODEL CALIB_TEXT KL_TEXT [GIB]
# Calibrate on CALIB_TEXT only, never on the KL text. Each step skips what exists, so rerun to resume.
# base.q4zb must be the GPTQ file (gate_up bp3, down q4) in the table's rotation: the
# sensitivities are taken against its GPTQ errors.
set -eu
M=$1 CAL=$2 KLT=$3 GIB=${4:-14}
ZN=${ZN:-zig-out/bin/zn}
# 1. one GPTQ walk: the base file (rotated) and every format's held-out error
if [ ! -f base.q4zb ]; then
  $ZN quant --gptq --bitplane --rotate --model "$M" --text "$CAL" --out base.q4zb --errors errs.json
elif [ ! -f errs.json ]; then
  $ZN quant --gptq --bitplane --rotate --model "$M" --text "$CAL" --errors errs.json
fi
# 2. a short reference for the sensitivities, the usual one for the result
[ -f ref128.kl ] || $ZN kld --model "$M" --text "$KLT" --save ref128.kl --tokens 128
[ -f ref.kl ] || $ZN kld --model "$M" --text "$KLT" --save ref.kl
# 3. KL with each layer's gate_up / down one format lower (2 runs a layer; resumes)
$ZN kld --model "$M" --experts base.q4zb --ref ref128.kl --xsens sens.json
# 4. the plan (proxy-only instead: drop --sens, add --base-kl <KL of base.q4zb>)
$ZN alloc --errors errs.json --sens sens.json --budget-gib "$GIB" --out plan.json
# 5. the mixed file and its KL
$ZN quant --gptq --bitplane --rotate --alloc plan.json --model "$M" --text "$CAL" --out mixed.q4zb
$ZN kld --model "$M" --experts mixed.q4zb --ref ref.kl
