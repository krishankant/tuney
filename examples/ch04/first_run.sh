#!/bin/bash
# Train on the 102 messages, then label the dev set with the result. Needs an Apple Silicon Mac.
set -euo pipefail
uv run tuney train ch04-v1 --data v1 --steps 300 --seed 0
uv run tuney eval --model small --adapter adapters/ch04-v1 --out ch04-v1
