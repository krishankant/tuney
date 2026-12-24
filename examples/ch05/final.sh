#!/bin/bash
# The final test set, once: the adapter our rule chose, and the two untuned setups. No choices after this.
# Your replies go to my-runs/.
set -euo pipefail
uv run tuney eval --set final --final --model small --adapter adapters/ch05-v2-urgent-s1 --runs my-runs --out ch05-final-tuned
uv run tuney eval --set final --final --model small --runs my-runs --out ch05-final-small-zero
uv run tuney eval --set final --final --model big --shots few --runs my-runs --out ch05-final-big-few
