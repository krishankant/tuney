#!/bin/bash
# The same adapter four ways: on the 4-bit and the full-precision model, kept separate and merged in.
# Needs adapters/ch05-v2-urgent-s1 (examples/ch05/nine_runs.sh). Downloads about 1.2 GB the first time.
# Your replies go to my-runs/.
set -euo pipefail
adapter=adapters/ch05-v2-urgent-s1
for size in 4bit bf16; do
  base="mlx-community/Qwen3-0.6B-$size"
  [ -d "models/tuned-$size" ] || uv run tuney merge --model "$base" --adapter "$adapter" --out "models/tuned-$size"
  uv run tuney eval --model "mlx:$base" --adapter "$adapter" --runs my-runs --out "ch08-$size-separate"
  uv run tuney eval --model "mlx:models/tuned-$size" --runs my-runs --out "ch08-$size-merged"
done
