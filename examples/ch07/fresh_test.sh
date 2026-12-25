#!/bin/bash
# The fresh test set, once: nine tuned models, and the two untuned setups for chapter 09.
# Needs the adapters from examples/ch05/nine_runs.sh and six_runs.sh. Your replies go to my-runs/.
set -euo pipefail
for seed in 0 1 2; do
  for run in ch05-v2-urgent ch07-teacher ch07-teacher-fixed; do
    uv run tuney eval --set final2 --final --model small --adapter "adapters/$run-s$seed" --runs my-runs --out "ch07-fresh-${run#ch0?-}-s$seed"
  done
done
uv run tuney eval --set final2 --final --model small --runs my-runs --out ch07-fresh-small-zero
uv run tuney eval --set final2 --final --model big --shots few --runs my-runs --out ch07-fresh-big-few
