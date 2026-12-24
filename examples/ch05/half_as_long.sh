#!/bin/bash
# The same nine runs, stopped at 300 steps. With the same seed, these are the first half of the 600-step runs.
# Your replies go to my-runs/.
set -euo pipefail
for mix in v1 v2-same v2-urgent; do
  for seed in 0 1 2; do
    name="ch05-$mix-300-s$seed"
    if [ ! -d "adapters/$name" ]; then
      uv run tuney train "$name" --data "$mix" --valid valid,valid-v2 --steps 300 --seed "$seed"
    fi
    uv run tuney eval --model small --adapter "adapters/$name" --runs my-runs --out "$name"
  done
done
