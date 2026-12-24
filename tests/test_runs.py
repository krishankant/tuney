import json

import pytest

from tuney import cli
from tuney.data import Example
from tuney.models import FakeModel, ModelUnavailable
from tuney.runs import RunError, load_run, run

GOOD = '{"intent":"order_status","order_id":null,"urgency":"normal"}'
XS = [Example(f"d-{i}", f"message {w}", "order_status", None, "normal")
      for i, w in enumerate(["one", "two", "three", "four", "five"])]


def ids(path):
    return [r.id for r in load_run(path)[1]]


def test_run_saves_raw_replies_and_settings(tmp_path):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(GOOD, "stop")] * 4 + [("{", "length")]), XS, [], p, set_name="dev")
    header, replies = load_run(p)
    assert (header["set"], header["model"], header["shots"], header["max_tokens"]) == ("dev", "fake", 0, 300)
    assert [r.finish for r in replies] == ["stop"] * 4 + ["length"] and replies[4].text == "{"


def test_interrupted_run_resumes_without_repeating(tmp_path):
    p = tmp_path / "r.jsonl"
    with pytest.raises(KeyboardInterrupt):
        run(FakeModel([(GOOD, "stop")] * 2 + [KeyboardInterrupt()]), XS, [], p, set_name="dev")
    again = FakeModel([(GOOD, "stop")] * 3)
    run(again, XS, [], p, set_name="dev")
    assert ids(p) == [e.id for e in XS]
    assert [m[-1]["content"] for m in again.seen] == ["message three", "message four", "message five"]


@pytest.mark.parametrize("cut", [1, 20])
def test_half_written_last_line_is_asked_again(tmp_path, cut):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(GOOD, "stop")] * 2), XS[:2], [], p, set_name="dev")
    p.write_bytes(p.read_bytes()[:-1 - cut])
    run(FakeModel([(GOOD, "stop")]), XS[:2], [], p, set_name="dev")
    assert ids(p) == ["d-0", "d-1"]


def test_run_cut_during_the_header_starts_again(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"set": "de')
    run(FakeModel([(GOOD, "stop")] * 5), XS, [], p, set_name="dev")
    assert len(ids(p)) == 5


@pytest.mark.parametrize("change,field", [
    ({"max_tokens": 80}, "max_tokens"), ({"shots": XS[:1]}, "shots"), ({"examples": XS[:3]}, "messages_sha"),
    ({"set_name": "valid"}, "set"), ({"model": "other"}, "model")])
def test_resume_with_other_settings_is_refused(tmp_path, change, field):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(GOOD, "stop")] * 5), XS, [], p, set_name="dev")
    before = p.read_bytes()
    kw = {"examples": XS, "shots": [], "set_name": "dev", **change}
    model = FakeModel([], name=kw.pop("model", "fake"))
    with pytest.raises(RunError, match=field):
        run(model, kw.pop("examples"), kw.pop("shots"), p, **kw)
    assert p.read_bytes() == before


def test_a_file_that_is_not_a_run_is_refused_and_untouched(tmp_path):
    p = tmp_path / "notes.jsonl"
    p.write_text('{"id": "hello"}\n')
    with pytest.raises(RunError, match="not a run file"):
        run(FakeModel([]), XS, [], p, set_name="dev")
    assert p.read_text() == '{"id": "hello"}\n'


def test_a_broken_line_in_the_middle_is_an_error(tmp_path):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(GOOD, "stop")] * 5), XS, [], p, set_name="dev")
    lines = p.read_text().splitlines()
    lines[2] = lines[2][:10] + "}{"
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(RunError, match=":3:"):
        load_run(p)


@pytest.mark.parametrize("char", ["\u2028", "\u0085", "\x0c", "\r"])
def test_unusual_line_characters_in_a_reply_are_kept(tmp_path, char):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(f"a{char}b", "stop")] * 5), XS, [], p, set_name="dev")
    assert [r.text for r in load_run(p)[1]] == [f"a{char}b"] * 5


def test_a_run_can_be_cut_anywhere_twice_and_still_finish(tmp_path):
    p = tmp_path / "r.jsonl"
    run(FakeModel([(GOOD, "stop")]), XS[:1], [], p, set_name="dev")
    whole = p.read_bytes()
    for cut in range(len(whole)):
        for extra in (b"", b"\n", b'\n{"resu', b'\n{"resumed": true}'):
            p.write_bytes(whole[:cut] + extra)
            for _ in range(2):
                run(FakeModel([(GOOD, "stop")]), XS[:1], [], p, set_name="dev")
                assert ids(p) == ["d-0"], (cut, extra)


# the commands

@pytest.fixture
def fake(monkeypatch):
    def use(script, **kw):
        model = FakeModel(script, **kw)
        monkeypatch.setattr(cli, "open_model", lambda name, adapter=None: model)
        return model
    return use


def test_final_set_is_refused_without_the_final_flag(tmp_path, capsys, fake):
    model = fake([])
    assert cli.main(["eval", "--model", "small", "--set", "final", "--out", "x", "--runs", str(tmp_path)]) == 2
    assert "sealed" in capsys.readouterr().err
    assert model.seen == [] and list(tmp_path.iterdir()) == []


def test_eval_then_score_then_compare(tmp_path, capsys, fake):
    for name in ("a", "b"):
        fake([(GOOD, "stop")] * 12)
        assert cli.main(["eval", "--model", "small", "--set", "valid", "--out", name, "--runs", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    a, b = str(tmp_path / "a.jsonl"), str(tmp_path / "b.jsonl")
    assert cli.main(["score", a, b]) == 0
    out = capsys.readouterr().out
    assert "always the same answer" in out and "0/3" in out  # urgent caught
    assert next(x for x in printed.splitlines() if x.startswith("a ")) in out
    assert cli.main(["compare", a, b]) == 0
    assert "can't tell" in capsys.readouterr().out


def test_unfinished_run_is_not_scored(tmp_path, capsys, fake):
    fake([(GOOD, "stop")] * 3 + [KeyboardInterrupt()])
    args = ["eval", "--model", "small", "--set", "valid", "--out", "a", "--runs", str(tmp_path)]
    assert cli.main(args) == 130
    assert "same command" in capsys.readouterr().err
    assert cli.main(["score", str(tmp_path / "a.jsonl")]) == 1
    assert "3 of 12" in capsys.readouterr().err


def test_model_unavailable_is_one_clear_line_and_stops_at_once(tmp_path, capsys, fake):
    model = fake([ModelUnavailable("Ollama isn't running")])
    assert cli.main(["eval", "--model", "big", "--out", "x", "--runs", str(tmp_path)]) == 1
    assert capsys.readouterr().err.strip() == "Ollama isn't running" and len(model.seen) == 1


@pytest.mark.parametrize("name", ["../x", "a/b", "", ".hidden"])
def test_run_name_must_be_a_plain_name(tmp_path, capsys, fake, name):
    fake([])
    assert cli.main(["eval", "--model", "small", "--out", name, "--runs", str(tmp_path)]) == 2


def test_runs_on_different_sets_cannot_be_compared(tmp_path, capsys, fake):
    from tuney.data import DATA, load
    for name in ("valid", "dev"):
        n = len(load(DATA / f"{name}.jsonl"))
        fake([(GOOD, "stop")] * n)
        assert cli.main(["eval", "--model", "small", "--set", name, "--out", name, "--runs", str(tmp_path)]) == 0
    assert cli.main(["compare", str(tmp_path / "valid.jsonl"), str(tmp_path / "dev.jsonl")]) == 1
    assert "different" in capsys.readouterr().err


def test_ask_prints_the_reply_and_what_was_read(capsys, fake):
    fake([("```json\n" + GOOD + "\n```", "stop")])
    assert cli.main(["ask", "Where is it?", "--model", "small"]) == 0
    out = capsys.readouterr().out
    assert "```json" in out and json.dumps(json.loads(GOOD)) in out


def test_score_can_split_by_intent(capsys):
    assert cli.main(["score", "--by-intent", "runs/ch01-big-few.jsonl"]) == 0
    out = capsys.readouterr().out
    assert "damaged_item" in out and "17" in out


def test_score_of_a_folder_is_a_plain_message(capsys):
    assert cli.main(["score", "runs/"]) == 1
    assert "runs" in capsys.readouterr().err


def test_a_tiny_p_is_never_shown_as_zero(tmp_path, capsys):
    from tuney.data import load_set
    dev = load_set("dev")
    for name, right in (("good", True), ("bad", False)):
        script = [(json.dumps(e.label) if right else "{}", "stop") for e in dev]
        run(FakeModel(script), dev, [], tmp_path / f"{name}.jsonl", set_name="dev")
    assert cli.main(["compare", str(tmp_path / "good.jsonl"), str(tmp_path / "bad.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "p < 0.0001" in out and "p = 0.0000" not in out
