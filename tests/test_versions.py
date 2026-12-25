import json
from pathlib import Path

import pytest

from tuney.versions import VersionError, Versions


@pytest.fixture
def two(tmp_path):
    for n in ("a", "b"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "adapters.safetensors").write_bytes(n.encode())
    v = Versions(tmp_path / "versions.json")
    v.add("v1", tmp_path / "a")
    v.add("v2", tmp_path / "b", note="more urgent examples")
    return v


def test_nothing_is_live_until_told(two):
    assert two.live() is None
    two.go_live("v1")
    assert two.live()["name"] == "v1"


def test_roll_back_works_after_a_restart(two):
    two.go_live("v2")
    two.go_live("v1")
    again = Versions(two.path)
    assert again.roll_back() == "v2" and Versions(two.path).live()["name"] == "v2"


def test_nothing_to_go_back_to_is_said_and_changes_nothing(two):
    with pytest.raises(VersionError, match="nothing"):
        two.roll_back()
    two.go_live("v1")
    with pytest.raises(VersionError, match="nothing"):
        two.roll_back()
    assert two.live()["name"] == "v1"


def test_going_live_twice_does_not_break_rolling_back(two):
    for n in ("v2", "v1", "v1"):
        two.go_live(n)
    assert two.roll_back() == "v2"


@pytest.mark.parametrize("harm", ["missing", "changed"])
def test_a_missing_or_changed_adapter_cannot_go_live_or_be_rolled_back_to(two, tmp_path, harm):
    two.go_live("v1")
    two.go_live("v2")
    weights = tmp_path / "a" / "adapters.safetensors"
    weights.unlink() if harm == "missing" else weights.write_bytes(b"other")
    for act in (lambda: two.go_live("v1"), two.roll_back):
        with pytest.raises(VersionError):
            act()
    assert two.live()["name"] == "v2"


def test_names_are_plain_unique_and_known(two, tmp_path):
    for name in ("v1", "", "../x", "a b"):
        with pytest.raises(VersionError):
            two.add(name, tmp_path / "a")
    with pytest.raises(VersionError, match="no version"):
        two.go_live("v9")


@pytest.mark.parametrize("text", ["", "[]", "{", '{"versions": {}, "live": ["v9"]}', '{"versions": [], "live": []}'])
def test_a_damaged_file_is_reported(tmp_path, text):
    p = tmp_path / "versions.json"
    p.write_text(text)
    with pytest.raises(VersionError, match="versions.json"):
        Versions(p).live()


def test_every_change_is_logged(two):
    two.go_live("v1")
    two.go_live("v2")
    two.roll_back()
    assert [e["what"] for e in json.loads(two.path.read_text())["log"]] == [
        "added v1", "added v2", "v1 went live", "v2 went live", "rolled back from v2 to v1"]


def test_a_merged_model_is_identified_by_its_weights(tmp_path):
    from tuney.train import weights_sha
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "model.safetensors").write_bytes(b"one")
    first = weights_sha(tmp_path / "m")
    (tmp_path / "m" / "model.safetensors").write_bytes(b"two")
    assert weights_sha(tmp_path / "m") != first
    with pytest.raises(ValueError, match="no trained"):
        weights_sha(tmp_path)


def test_merging_needs_an_adapter_and_a_new_folder(tmp_path, monkeypatch):
    from tuney import merge
    monkeypatch.setattr(merge.subprocess, "run", lambda *a, **k: pytest.fail("should not start"))
    with pytest.raises(ValueError, match="no trained adapter"):
        merge.merge("m", str(tmp_path), tmp_path / "out")
    (tmp_path / "adapters.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="already exists"):
        merge.merge("m", str(tmp_path), tmp_path)


def test_a_version_without_a_note_can_be_listed(two, capsys):
    from tuney import cli
    state = json.loads(two.path.read_text())
    del state["versions"]["v1"]["note"]
    two.path.write_text(json.dumps(state))
    assert cli.main(["versions", "--file", str(two.path)]) == 0


def test_a_merge_that_fails_leaves_nothing_behind(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tuney import merge
    (tmp_path / "adapters.safetensors").write_bytes(b"x")

    def half(command, **k):
        folder = Path(command[command.index("--save-path") + 1])
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_bytes(b"half")
        return SimpleNamespace(returncode=code, stderr="disk full")

    monkeypatch.setattr(merge.subprocess, "run", half)
    code = 1
    with pytest.raises(ValueError, match="disk full"):
        merge.merge("m", str(tmp_path), tmp_path / "models" / "out")
    assert list((tmp_path / "models").iterdir()) == []
    code = 0
    merge.merge("m", str(tmp_path), tmp_path / "models" / "out")
    assert [p.name for p in (tmp_path / "models").iterdir()] == ["out"]
