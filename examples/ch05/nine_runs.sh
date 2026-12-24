#!/bin/bash
# Three training mixes, three seeds each, one at a time. Run it again to carry on after an interruption.
# Your replies go to my-runs/.
set -euo pipefail
for seed in 0 1 2; do
  for mix in v1 v2-same v2-urgent; do
    name="ch05-$mix-s$seed"
    if [ ! -d "adapters/$name" ]; then
      uv run tuney train "$name" --data "$mix" --valid valid,valid-v2 --steps 600 --seed "$seed"
    fi
    uv run tuney eval --model small --adapter "adapters/$name" --runs my-runs --out "$name"
  done
done
