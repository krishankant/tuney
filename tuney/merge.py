"""Merge an adapter into its base model, making one ordinary model folder."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .train import adapter_sha


def merge(model: str, adapter: str, out: Path) -> None:
    adapter_sha(adapter)  # says so if there's no adapter
    if out.exists():
        raise ValueError(f"{out} already exists. Use a new name.")
    done = subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", model, "--adapter-path", adapter,
                           "--save-path", str(out)], capture_output=True, text=True)
    if done.returncode:
        last = (done.stderr.strip().splitlines() or ["no message"])[-1]
        raise ValueError(f"merging failed: {last}")


def disk_mb(folder: Path | str) -> float:
    return round(sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6, 1)
