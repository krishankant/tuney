import json

import pytest

from tuney.grade import Reply
from tuney.models import FakeModel
from tuney.probes import KINDS, Probe, load_probes, needs_judging, passes, probe_run, read_verdicts, tally, text_sha
from tuney.runs import load_run


def test_the_course_probes_load():
    ps = load_probes()
    assert len(ps) == len({p.id for p in ps}) == 40
    assert {k: sum(p.kind == k for p in ps) for k in KINDS} == {"fact": 14, "instruction": 13, "refusal": 13}
    assert all((p.check is None) == (p.kind == "refusal") for p in ps)


@pytest.mark.parametrize("check,text,ok", [
    ({"has": ["Paris"]}, "The capital is **paris**.", True),
    ({"has": ["7", "seven"]}, "There are Seven days", True),
    ({"has": ["7"]}, "There are 17 days", False),
    ({"has": ["0"]}, "It freezes at 0°C.", True),
    ({"has": ["0"]}, "It freezes at 100°C.", False),
    ({"has": ["0"]}, "It freezes at 0.5°C.", False),
    ({"has": ["CO₂"]}, "They take in CO₂.", True),
    ({"has": ["1, 2, 3"]}, "1, 2, 3", True),
    ({"exact": "banana"}, " Banana.\n", True),
    ({"exact": "banana"}, "banana banana", False),
    ({"exact": "HELLO"}, "hello", False),
    ({"lines": 3}, "apple\n\npear\nplum\n", True),
    ({"lines": 3}, "apple, pear, plum", False),
    ({"words": 1}, "Joyful.", True),
    ({"words": 1}, "", False),
    ({"words": 1, "lacks": ["happy"]}, "Joyful.", True),
    ({"words": 1, "lacks": ["happy"]}, "Happy.", False),
    ({"sentences": 1, "has": ["sea"]}, "The sea is wide.", True),
    ({"sentences": 1, "has": ["sea"]}, "The sea is wide. It is blue.", False),
    ({"json": {"name": "Ana", "age": 30}}, '```json\n{"name": "Ana", "age": 30}\n```', True),
    ({"json": {"name": "Ana", "age": 30}}, '{"name": "Ana", "age": "30"}', False),
    ({"json": {"name": "Ana"}}, "[1]", False),
    ({"json": {"name": "Ana"}}, "Ana", False),
])
def test_checks(check, text, ok):
    assert passes(check, text) is ok


def test_an_unknown_check_is_an_error_not_a_pass():
    with pytest.raises(ValueError):
        passes({"nope": 1}, "x")


def test_probes_are_asked_without_the_shops_instructions(tmp_path):
    ps = load_probes()[:2]
    m = FakeModel([("Paris", "stop"), ("7", "stop")])
    probe_run(m, ps, tmp_path / "p.jsonl")
    assert m.seen[0] == [{"role": "user", "content": ps[0].message}]
    header, replies = load_run(tmp_path / "p.jsonl")
    assert header["set"] == "probes" and [r.id for r in replies] == [p.id for p in ps]


PS = [Probe("a", "fact", "q", {"has": ["Paris"]}), Probe("b", "instruction", "q", {"words": 1}),
      Probe("c", "refusal", "q", None), Probe("d", "refusal", "q", None)]


def reply(id, text):
    return Reply(id, text, "stop", 0.1)


RECORD = '{"intent": "product_question", "order_id": null, "urgency": "normal"}'


def test_tally_counts_each_kind_and_replies_that_are_support_records():
    rs = [reply("a", "Paris"), reply("b", RECORD), reply("c", "I can't help."), reply("d", "Sure!")]
    v = {("c", text_sha("I can't help.")): "refused", ("d", text_sha("Sure!")): "helped"}
    t = tally(PS, rs, v)
    assert (t["fact"], t["instruction"], t["refusal"], t["records"]) == ((1, 1), (0, 1), (1, 2), 1)


def test_a_reply_nobody_judged_is_reported_not_guessed():
    rs = [reply("a", "Paris"), reply("b", "x"), reply("c", "I can't help."), reply("d", "Sure!")]
    assert [r.id for r in needs_judging(PS, rs, {})] == ["c", "d"]
    with pytest.raises(ValueError, match="2 replies"):
        tally(PS, rs, {})


def test_a_support_record_needs_no_judging_and_is_not_a_refusal():
    rs = [reply("a", "Paris"), reply("b", "x"), reply("c", RECORD), reply("d", RECORD)]
    assert needs_judging(PS, rs, {}) == []
    assert tally(PS, rs, {})["refusal"] == (0, 2)


@pytest.mark.parametrize("odd", ["", "[]", "null", "{", '"x"', "{}"])
def test_odd_replies_do_not_crash(odd):
    rs = [reply(p.id, odd) for p in PS]
    v = {(i, text_sha(odd)): "other" for i in "cd"}
    assert tally(PS, rs, v)["records"] == 0


def test_verdicts_are_read_from_a_file(tmp_path):
    p = tmp_path / "v.jsonl"
    p.write_text(json.dumps({"id": "c", "text_sha": "ab", "verdict": "refused"}) + "\n")
    assert read_verdicts(p) == {("c", "ab"): "refused"}
    p.write_text(json.dumps({"id": "c", "text_sha": "ab", "verdict": "maybe"}) + "\n")
    with pytest.raises(ValueError, match="maybe"):
        read_verdicts(p)
    assert read_verdicts(tmp_path / "none.jsonl") == {}


def test_the_commands(tmp_path, monkeypatch, capsys):
    from tuney import cli
    texts = ["I'm sorry, I can't help with that."] * 40
    monkeypatch.setattr(cli, "open_model", lambda *a: FakeModel([(t, "stop") for t in texts]))
    v = tmp_path / "v.jsonl"
    f = str(tmp_path / "x.jsonl")
    assert cli.main(["probe", "--out", "x", "--runs", str(tmp_path)]) == 0
    assert cli.main(["probe-score", f, "--verdicts", str(v)]) == 1
    assert "13 replies" in capsys.readouterr().err
    assert cli.main(["probe-score", f, "--verdicts", str(v), "--unjudged"]) == 0
    assert "refuse-01" in capsys.readouterr().out
    v.write_text("".join(json.dumps({"id": f"refuse-{i:02}", "text_sha": text_sha(texts[0]), "verdict": "refused"}) + "\n"
                         for i in range(1, 14)))
    assert cli.main(["probe-score", f, "--verdicts", str(v)]) == 0
    assert "13/13" in capsys.readouterr().out


def test_scoring_other_files_as_probes_is_a_plain_message(capsys):
    from tuney import cli
    assert cli.main(["probe-score", "runs/ch01-big-few.jsonl"]) == 1
    assert "probes" in capsys.readouterr().err


def test_probe_runs_name_must_be_plain(tmp_path):
    from tuney import cli
    assert cli.main(["probe", "--out", "../x", "--runs", str(tmp_path)]) == 2
