#!/bin/bash
# Train on the 102 messages, then label the dev set with the result. Needs an Apple Silicon Mac.
# Your replies go to my-runs/, next to the course's own in runs/.
set -euo pipefail
if [ ! -d adapters/ch04-v1 ]; then
  uv run tuney train ch04-v1 --data v1 --steps 300 --seed 0
fi
uv run tuney eval --model small --adapter adapters/ch04-v1 --runs my-runs --out ch04-v1
