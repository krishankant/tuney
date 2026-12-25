"""Train an adapter with mlx-lm, and record what went in and what came out."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from .data import Example
from .models import SMALL, ModelUnavailable
from .prompt import messages


class TrainError(ValueError):
    pass


@dataclass(frozen=True)
class Spec:
    data: str
    steps: int
    seed: int
    model: str = SMALL
    learning_rate: float = 1e-4
    layers: int = 8
    rank: int = 8
    scale: float = 20.0
    batch: int = 1


Report = Callable[[str, int, float], None]  # "train" or "valid", the step, the loss


def chat_rows(examples: list[Example]) -> list[dict]:
    """The same prompt the model will get later, followed by the right answer."""
    return [{"messages": [*messages(e.message, []), {"role": "assistant", "content": json.dumps(e.label)}]}
            for e in examples]


def adapter_sha(folder: Path | str) -> str:
    """Identifies the trained weights themselves, whatever the folder is called."""
    path = Path(folder) / "adapters.safetensors"
    if not path.is_file():
        raise TrainError(f"no trained adapter in {folder}")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def weights_sha(model: Path | str) -> str:
    """The same for a whole model on disk, such as a merged one. Read in pieces, as it can be over a gigabyte."""
    files = sorted(Path(model).glob("model*.safetensors"))
    if not files:
        raise TrainError(f"no trained model in {model}")
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as f:
            while piece := f.read(1 << 20):
                digest.update(piece)
    return digest.hexdigest()[:16]


def train_adapter(name: str, spec: Spec, examples: list[Example], valid: list[Example], *,
                  adapters: Path, records: Path, backend=None) -> dict:
    """Train in a hidden folder, and give it its real name only once the run has finished.

    If a record exists but its adapter doesn't, as in a fresh copy of the course, the adapter is trained
    again. The record is left as it is, and `same_as_record` says whether the weights came out identical.
    """
    if not re.fullmatch(r"\w[\w.-]*", name):
        raise TrainError(f"a run needs a plain name, not {name!r}")
    if spec.steps < 1:
        raise TrainError("--steps must be 1 or more")
    home, record = adapters / name, records / f"{name}.json"
    if home.exists():
        raise TrainError(f"there is already a run called {name!r}. Use a new name.")
    old = json.loads(record.read_text(encoding="utf-8")) if record.exists() else None
    adapters.mkdir(parents=True, exist_ok=True)
    records.mkdir(parents=True, exist_ok=True)
    losses: list[list] = []

    def report(kind: str, step: int, loss: float) -> None:
        if not math.isfinite(loss):
            raise TrainError(f"the {kind} loss became {loss} at step {step}. Try a lower learning rate.")
        losses.append([kind, step, round(loss, 4)])

    work = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=adapters))
    try:
        data, made = work / "data", work / "adapter"
        data.mkdir()
        hashes = {}
        for part, rows in (("train", chat_rows(examples)), ("valid", chat_rows(valid))):
            text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            (data / f"{part}.jsonl").write_text(text, encoding="utf-8")
            hashes[part] = hashlib.sha256(text.encode()).hexdigest()[:16]
        want = {"settings": asdict(spec), "data_sha": hashes["train"], "valid_sha": hashes["valid"]}
        if old and (differs := [k for k in want if old.get(k) != want[k]]):
            raise TrainError(f"{record} describes a run with a different {differs[0]}. Use a new name.")
        start = time.perf_counter()
        extra = (backend or mlx_backend)(spec, data, made, report)
        result = {**want, "messages": len(examples), "valid_messages": len(valid), "adapter_sha": adapter_sha(made),
                  "seconds": round(time.perf_counter() - start, 1), **(extra or {}), "losses": losses}
        if old is None:  # the record comes first, so there is never an adapter without one
            record.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        os.replace(made, home)
    finally:
        shutil.rmtree(work)
    return result if old is None else {**result, "same_as_record": result["adapter_sha"] == old["adapter_sha"]}


def loss_table(losses: list) -> list[tuple[int, float | None, float | None]]:
    """(step, training loss, validation loss). mlx-lm validates just before a step, so 49 goes with 50."""
    train = {step: loss for kind, step, loss in losses if kind == "train"}
    valid = {step + (step > 0): loss for kind, step, loss in losses if kind == "valid"}
    return [(s, train.get(s), valid.get(s)) for s in sorted(train | valid)]


def mlx_backend(spec: Spec, data_dir: Path, adapter_dir: Path, report: Report) -> dict:
    try:
        import mlx.core as mx
        import numpy as np
        from mlx_lm import load
        from mlx_lm.lora import CONFIG_DEFAULTS, train_model
        from mlx_lm.tuner.callbacks import TrainingCallback
        from mlx_lm.tuner.datasets import load_dataset
    except ImportError:
        raise ModelUnavailable("Training needs MLX, on an Apple Silicon Mac: uv sync --extra mlx") from None
    from types import SimpleNamespace

    class Watch(TrainingCallback):
        def on_train_loss_report(self, info):
            report("train", info["iteration"], float(info["train_loss"]))

        def on_val_loss_report(self, info):
            report("valid", info["iteration"], float(info["val_loss"]))

    every = max(1, min(50, spec.steps // 6))
    args = SimpleNamespace(**{
        **CONFIG_DEFAULTS, "train": True, "model": spec.model, "data": str(data_dir), "adapter_path": str(adapter_dir),
        "seed": spec.seed, "iters": spec.steps, "learning_rate": spec.learning_rate, "batch_size": spec.batch,
        "num_layers": spec.layers, "lora_parameters": {"rank": spec.rank, "dropout": 0.0, "scale": spec.scale},
        "mask_prompt": True,         # only the answer counts towards the loss
        "val_batches": -1,           # all the validation messages, not the first 25
        "max_seq_length": 512, "steps_per_report": every, "steps_per_eval": every,
        "save_every": spec.steps + 1,  # only the final weights
    })
    # Not mlx_lm.lora.run(): version 0.32.2 replaces the callback it is given, so losses would be lost.
    np.random.seed(spec.seed)
    model, tokenizer = load(spec.model)
    train_set, valid_set, _ = load_dataset(args, tokenizer)
    train_model(args, model, train_set, valid_set, Watch())
    return {"peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2)}
