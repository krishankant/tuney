#!/bin/bash
# Forty questions outside the job, for the model without an adapter and with each v2-urgent adapter.
# Your replies go to my-runs/probes/.
set -euo pipefail
uv run tuney probe --model small --runs my-runs/probes --out untuned
for seed in 0 1 2; do
  uv run tuney probe --model small --adapter "adapters/ch05-v2-urgent-s$seed" --runs my-runs/probes --out "tuned-s$seed"
done
