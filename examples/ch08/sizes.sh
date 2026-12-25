#!/bin/bash
# Disk and memory for the four setups made by compress.sh.
set -euo pipefail
export HF_HUB_DISABLE_PROGRESS_BARS=1
for size in 4bit bf16; do
  uv run python examples/ch08/how_big.py "mlx-community/Qwen3-0.6B-$size" adapters/ch05-v2-urgent-s1
  uv run python examples/ch08/how_big.py "models/tuned-$size"
done
