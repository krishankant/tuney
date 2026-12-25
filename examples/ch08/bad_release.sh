#!/bin/bash
# Put a bad version live, catch it, and go back, without restarting the service.
# Needs adapters/ch05-v2-urgent-s1 and adapters/ch04-v1. Starts from an empty versions file of its own.
set -euo pipefail
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1
file=$(mktemp -d)/versions.json
v() { echo "\$ tuney versions $*"; uv run tuney versions --file "$file" "$@"; echo; }
check() { echo "\$ tuney canary"; uv run tuney canary || true; echo; }
v add v1 --adapter adapters/ch05-v2-urgent-s1 --note "270 messages, 40% urgent"
v add v2 --adapter adapters/ch04-v1 --note "old data, quick to train"
v live v1
uv run tuney serve --file "$file" & server=$!
trap 'kill $server 2>/dev/null' EXIT
for _ in $(seq 60); do curl -s -o /dev/null localhost:8017/health && break; sleep 1; done
echo; check
v live v2
check
v back
check
curl -s localhost:8017/label -H 'Content-Type: application/json' -d '{"message": "The tent pole in 9801 is bent and we go on Friday"}'; echo
curl -s localhost:8017/health; echo
