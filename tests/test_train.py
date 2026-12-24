import json
import math

import pytest

from tuney import cli, train
from tuney.data import Example
from tuney.models import FakeModel
from tuney.prompt import messages
from tuney.runs import RunError, load_run, run
from tuney.train import Spec, TrainError, adapter_sha, chat_rows, train_adapter

XS = [Example(f"t-{i}", f"message {i}", "order_status", None, "normal") for i in range(3)]
VS = [Example("v-0", "valid", "cancel_order", "1042", "high")]
SPEC = Spec(data="v1", steps=20, seed=3)


def backend(spec, data_dir, adapter_dir, report):
    """Stands in for mlx-lm: writes a small adapter and reports some losses."""
    assert [len((data_dir / f"{n}.jsonl").read_text().splitlines()) for n in ("train", "valid")] == [3, 1]
    report("valid", 0, 2.0)
    report("train", 10, 1.0)
    report("valid", 20, 0.5)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapters.safetensors").write_bytes(b"weights %d" % spec.seed)
    (adapter_dir / "adapter_config.json").write_text("{}")
    return {"peak_memory_gb": 1.5}


def go(tmp_path, name="a", spec=SPEC, backend=backend):
    return train_adapter(name, spec, XS, VS, adapters=tmp_path / "adapters", records=tmp_path / "rec", backend=backend)


def test_training_rows_use_the_same_prompt_as_asking():
    (row,) = chat_rows(VS)
    assert row["messages"][:-1] == messages("valid", [])
    assert json.loads(row["messages"][-1]["content"]) == VS[0].label
    assert row["messages"][-1]["role"] == "assistant"


def test_a_run_is_recorded(tmp_path):
    rec = go(tmp_path)
    assert json.loads((tmp_path / "rec" / "a.json").read_text()) == rec
    assert rec["settings"]["seed"] == 3 and rec["settings"]["steps"] == 20 and rec["settings"]["data"] == "v1"
    assert (rec["messages"], rec["valid_messages"], rec["peak_memory_gb"]) == (3, 1, 1.5)
    assert rec["losses"] == [["valid", 0, 2.0], ["train", 10, 1.0], ["valid", 20, 0.5]]
    assert rec["adapter_sha"] == adapter_sha(tmp_path / "adapters" / "a")


def test_the_data_hash_covers_labels_too(tmp_path):
    a = go(tmp_path)["data_sha"]
    global XS
    old, XS = XS, [*XS[:2], Example("t-2", "message 2", "order_status", None, "high")]
    try:
        assert go(tmp_path, "b")["data_sha"] != a
    finally:
        XS = old


def test_a_name_is_never_reused(tmp_path):
    go(tmp_path)
    with pytest.raises(TrainError, match="already"):
        go(tmp_path)


@pytest.mark.parametrize("stop", [KeyboardInterrupt, RuntimeError("out of memory")])
def test_an_interrupted_run_leaves_no_adapter_and_can_be_started_again(tmp_path, stop):
    def broken(spec, data_dir, adapter_dir, report):
        backend(spec, data_dir, adapter_dir, report)
        raise stop

    with pytest.raises((KeyboardInterrupt, RuntimeError)):
        go(tmp_path, backend=broken)
    assert not (tmp_path / "adapters" / "a").exists() and not (tmp_path / "rec" / "a.json").exists()
    go(tmp_path)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_loss_that_blows_up_is_a_failure(tmp_path, bad):
    def diverges(spec, data_dir, adapter_dir, report):
        backend(spec, data_dir, adapter_dir, report)
        report("train", 20, bad)

    with pytest.raises(TrainError, match="learning rate"):
        go(tmp_path, backend=diverges)
    assert not (tmp_path / "adapters" / "a").exists()


@pytest.mark.parametrize("name", ["../x", "", ".hidden", "a/b"])
def test_odd_names_are_refused(tmp_path, name):
    with pytest.raises(TrainError):
        go(tmp_path, name)


def test_nothing_else_in_the_adapters_folder_is_touched(tmp_path):
    (tmp_path / "adapters" / "mine").mkdir(parents=True)
    (tmp_path / "adapters" / "mine" / "f").write_text("keep")
    go(tmp_path)
    assert (tmp_path / "adapters" / "mine" / "f").read_text() == "keep"


def test_a_run_file_knows_exactly_which_adapter_made_it(tmp_path):
    p = tmp_path / "r.jsonl"
    m = FakeModel([("{}", "stop")] * 3, adapter="adapters/a")
    m.adapter_sha = "one"
    run(m, XS, [], p, set_name="dev")
    assert load_run(p)[0]["adapter_sha"] == "one"
    m.adapter_sha = "two"
    with pytest.raises(RunError, match="adapter_sha"):
        run(m, XS, [], p, set_name="dev")


def test_runs_saved_before_adapter_hashes_still_carry_on(tmp_path):
    p = tmp_path / "r.jsonl"
    run(FakeModel([("{}", "stop")] * 3), XS, [], p, set_name="dev")
    lines = p.read_text().splitlines()
    head = json.loads(lines[0])
    del head["adapter_sha"]
    p.write_text("\n".join([json.dumps(head), *lines[1:2]]) + "\n")
    run(FakeModel([("{}", "stop")] * 2), XS, [], p, set_name="dev")
    assert len(load_run(p)[1]) == 3


def test_a_missing_adapter_is_a_plain_message(tmp_path):
    with pytest.raises(TrainError, match="no trained adapter"):
        adapter_sha(tmp_path / "nope")


def test_the_command(tmp_path, monkeypatch, capsys):
    seen = []

    def fake(spec, data_dir, adapter_dir, report):
        seen.append(spec)
        report("valid", 0, 2.0)
        adapter_dir.mkdir(parents=True, exist_ok=True)
        (adapter_dir / "adapters.safetensors").write_bytes(b"w")
        return {"peak_memory_gb": 1.0}

    monkeypatch.setattr(train, "mlx_backend", fake)
    args = ["train", "x", "--steps", "7", "--seed", "2", "--adapters", str(tmp_path / "a"), "--records", str(tmp_path / "r")]
    assert cli.main(args) == 0
    assert (seen[0].steps, seen[0].seed, seen[0].data) == (7, 2, "v1")
    assert cli.main(args) == 1
    assert cli.main([*args[:1], "y", "--steps", "0", *args[4:]]) == 1
    assert "102 messages" in capsys.readouterr().out


def test_validation_just_before_a_step_shares_its_row():
    from tuney.train import loss_table
    losses = [["valid", 0, 2.0], ["valid", 49, 0.2], ["train", 50, 0.3], ["valid", 59, 0.1], ["train", 60, 0.25]]
    assert loss_table(losses) == [(0, None, 2.0), (50, 0.3, 0.2), (60, 0.25, 0.1)]
    assert loss_table([["train", 1, 0.5], ["valid", 0, 2.0]]) == [(0, None, 2.0), (1, 0.5, None)]


def course_records():
    from pathlib import Path
    return sorted(Path("runs/train").glob("*.json"))


@pytest.mark.parametrize("record", course_records(), ids=lambda p: p.stem)
def test_every_adapter_in_the_course_can_be_rebuilt_from_a_fresh_copy(tmp_path, record):
    from tuney.data import load_set
    from tuney.data.mixes import load_mix
    saved = json.loads(record.read_text())
    (tmp_path / "rec").mkdir()
    copy = tmp_path / "rec" / record.name
    copy.write_bytes(record.read_bytes())
    valid = load_set("valid") + (load_set("valid-v2") if saved["valid_messages"] == 40 else [])

    def fake(spec, data_dir, adapter_dir, report):
        adapter_dir.mkdir()
        (adapter_dir / "adapters.safetensors").write_bytes(b"another machine")

    spec = Spec(**saved["settings"])
    rec = train_adapter(record.stem, spec, load_mix(spec.data), valid, adapters=tmp_path / "a", records=tmp_path / "rec",
                        backend=fake)
    assert rec["same_as_record"] is False
    assert (tmp_path / "a" / record.stem / "adapters.safetensors").exists()
    assert copy.read_bytes() == record.read_bytes()


def test_a_rebuild_says_when_the_weights_are_identical(tmp_path):
    import shutil
    go(tmp_path)
    shutil.rmtree(tmp_path / "adapters" / "a")
    assert go(tmp_path)["same_as_record"] is True


def test_a_rebuild_with_other_settings_or_data_is_refused(tmp_path):
    import shutil
    go(tmp_path)
    shutil.rmtree(tmp_path / "adapters" / "a")
    with pytest.raises(TrainError, match="settings"):
        go(tmp_path, spec=Spec(data="v1", steps=21, seed=3))
    with pytest.raises(TrainError, match="data_sha"):
        train_adapter("a", SPEC, XS[:2], VS, adapters=tmp_path / "adapters", records=tmp_path / "rec", backend=backend)


def test_if_the_record_cannot_be_saved_there_is_no_adapter_without_one(tmp_path, monkeypatch):
    from pathlib import Path
    real = Path.write_text

    def full(self, *a, **k):
        if self.parent.name == "rec":
            raise OSError("disk full")
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "write_text", full)
    with pytest.raises(OSError):
        go(tmp_path)
    assert not (tmp_path / "adapters" / "a").exists()


@pytest.mark.parametrize("sets", ["final", "dev", "valid,final", ""])
def test_only_validation_sets_can_be_used_while_training(tmp_path, monkeypatch, capsys, sets):
    monkeypatch.setattr(train, "mlx_backend", lambda *a: pytest.fail("should not train"))
    assert cli.main(["train", "x", "--valid", sets, "--adapters", str(tmp_path), "--records", str(tmp_path)]) == 1
    assert "valid" in capsys.readouterr().err


def test_stopping_training_does_not_promise_to_carry_on(tmp_path, monkeypatch, capsys):
    def stop(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(train, "mlx_backend", stop)
    assert cli.main(["train", "x", "--adapters", str(tmp_path / "a"), "--records", str(tmp_path / "r")]) == 130
    assert "from the beginning" in capsys.readouterr().err
