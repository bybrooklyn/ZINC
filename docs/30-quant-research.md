# 30 — Expert quantization research, December 2026

Work in progress (2026-12-07). Goal: expert KL 0.0675 -> 0.040 without slower decode.
Extends `24` section 2.

## 1. Decode speed: the expert kernel is DRAM-bound at 8 threads

`tools/xq_bench.c` (9700X, loaded desktop, min of 3 rounds; us a matrix, GB/s in brackets).
gate_up shape 1024 x 2048 (3 bpw + f16 scales), Q4 at the down shape 2048 x 512.

| kernel | hot 1T | hot 8T | cold 1T | cold 8T |
|---|---|---|---|---|
| bp3 zen5 asm (today) | 11.6-15.8 | 14.1-15.8 | 29.9-32.9 | 114-118 (56-57) |
| bp3 C | 18.1-19.5 | 19.0-20.0 | 29.0-34.1 | 110-123 (53-60) |
| bp3 C + zero points | 18.4-19.4 | 18.8-20.0 | 30.8-36.3 | 113-120 (55-58) |
| bp3 + LUT (any 8 levels) | 16.4-18.4 | 17.6-18.9 | 29.6-34.1 | 110-121 (54-59) |
| tcq7 (trellis, 128-entry table) | 12.4-15.0 | 12.7-14.7 | 35.7-42.2 | 102-123 (53-64) |
| tcq8 (trellis, 256-entry table) | 18.5-22.5 | 21.4-24.1 | 40.1-47.0 | 120-122 (54-55) |
| q4 (down shape) | 5.7-7.9 | 5.6-6.8 | 19.0-26.8 | 72-80 (54-60) |

TODO: findings, quality, recommendations, tonight's commands.
