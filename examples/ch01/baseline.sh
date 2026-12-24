#!/bin/bash
# Chapter 01: the four untuned setups on the dev set, one after the other, then one deliberate mistake.
# Run: bash examples/ch01/baseline.sh [folder]     (default: var/ch01; the course's own copies are in runs/)
set -e
out="${1:-var/ch01}"
uv run tuney eval --runs "$out" --model small --shots zero --out ch01-small-zero
uv run tuney eval --runs "$out" --model small --shots few --out ch01-small-few
uv run tuney eval --runs "$out" --model big --shots zero --out ch01-big-zero
uv run tuney eval --runs "$out" --model big --shots few --out ch01-big-few
uv run tuney eval --runs "$out" --model small --shots zero --max-tokens 80 --out ch01-small-zero-80
