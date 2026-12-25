"""Size on disk, and peak memory while answering five messages. One setup per call, so memory starts from zero.

Usage: uv run python examples/ch08/how_big.py MODEL [ADAPTER]
"""

import sys
from pathlib import Path

import mlx.core as mx
from huggingface_hub import hf_hub_download

from tuney.data import load_set
from tuney.merge import disk_mb
from tuney.models import open_model
from tuney.prompt import messages

name, adapter = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None
folder = name if Path(name).is_dir() else Path(hf_hub_download(name, "config.json", local_files_only=True)).parent
model = open_model(f"mlx:{name}", adapter)
for e in load_set("dev")[:5]:
    model.reply(messages(e.message, []), 100)
size = f"{disk_mb(folder):.0f}" + (f" + {disk_mb(adapter):.1f}" if adapter else "")
print(f"{Path(name).name + (' + adapter' if adapter else ''):28} {size:>12} MB on disk {mx.get_peak_memory() / 1e9:>6.2f} GB peak memory")
