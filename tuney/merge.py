"""Merge an adapter into its base model, making one ordinary model folder."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .train import adapter_sha


def merge(model: str, adapter: str, out: Path) -> None:
    adapter_sha(adapter)  # says so if there's no adapter
    if out.exists():
        raise ValueError(f"{out} already exists. Use a new name.")
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))  # so a half-made model never has the real name
    try:
        done = subprocess.run([sys.executable, "-m", "mlx_lm", "fuse", "--model", model, "--adapter-path", adapter,
                               "--save-path", str(work / "model")], capture_output=True, text=True)
        if done.returncode:
            last = (done.stderr.strip().splitlines() or ["no message"])[-1]
            raise ValueError(f"merging failed: {last}")
        os.replace(work / "model", out)
    finally:
        shutil.rmtree(work)


def disk_mb(folder: Path | str) -> float:
    return round(sum(p.stat().st_size for p in Path(folder).rglob("*") if p.is_file()) / 1e6, 1)
