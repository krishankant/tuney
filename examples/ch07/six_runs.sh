#!/bin/bash
# Two ways of using the teacher's labels, three seeds each, one at a time. Run it again to carry on.
# The third way, our own labels, was trained in chapter 05. Your replies go to my-runs/.
set -euo pipefail
for seed in 0 1 2; do
  for mix in teacher teacher-fixed; do
    name="ch07-$mix-s$seed"
    if [ ! -d "adapters/$name" ]; then
      uv run tuney train "$name" --data "$mix" --valid valid,valid-v2 --steps 600 --seed "$seed"
    fi
    uv run tuney eval --model small --adapter "adapters/$name" --runs my-runs --out "$name"
  done
done
