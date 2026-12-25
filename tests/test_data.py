import json
from pathlib import Path

import pytest

from tuney.data import DataError, Example, load
from tuney.data.check import balance, leaks, similarity

ROOT = Path(__file__).parents[1]
SHIPPED = sorted((ROOT / "data").glob("*.jsonl"))
SHIPPED = [p for p in SHIPPED if not p.name.endswith(".review.jsonl")]
GOOD = {"id": "x-1", "message": "Where is 1042?", "intent": "order_status", "order_id": "1042", "urgency": "normal"}


def ex(id, message, **kw):
    return Example(**{**GOOD, "order_id": None, **kw, "id": id, "message": message})


def test_copy_with_new_order_number_is_a_leak():
    assert similarity("Please cancel order 1083.", "please cancel order 4477") >= 0.95


def test_different_messages_about_the_same_thing_are_not_a_leak():
    assert similarity("Please cancel order 1083.", "Cancel the pre-order 4265.") < 0.6


def test_messages_with_no_letters_can_be_compared():
    assert similarity("?!", "?!") == 1.0
    assert similarity("?!", "Where is it") == 0.0


def test_leaks_are_found_across_sets_only():
    a, b = ex("a", "Please cancel order 1083."), ex("b", "please cancel order 4477!")
    assert leaks({"train": [a, b]}) == []
    (found,) = leaks({"train": [a], "dev": [b]})
    assert (found.a, found.b) == (("train", "a"), ("dev", "b"))


def test_balance_counts_each_label():
    b = balance([ex("a", "x", urgency="high"), ex("b", "y", order_id="12")])
    assert b == {"n": 2, "intent": {"order_status": 2}, "urgency": {"high": 1, "normal": 1}, "no_order_id": 1}


@pytest.mark.parametrize("bad", [{"urgency": "High"}, {"intent": "refund"}, {"order_id": 1042}, {"order_id": ""},
                                 {"message": "  "}, {"id": ""}, {"extra": 1}])
def test_bad_label_is_refused_with_its_line_number(tmp_path, bad):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({**GOOD, **bad}) + "\n")
    with pytest.raises(DataError, match=r"d\.jsonl:1:"):
        load(p)


@pytest.mark.parametrize("text", ["not json", "[]", '{"id": "x"}'])
def test_a_broken_line_is_refused_with_its_line_number(tmp_path, text):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps(GOOD) + "\n" + text + "\n")
    with pytest.raises(DataError, match=r"d\.jsonl:2:"):
        load(p)


def test_a_repeated_id_is_refused(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text((json.dumps(GOOD) + "\n") * 2)
    with pytest.raises(DataError, match="x-1"):
        load(p)


def test_every_shipped_file_loads_and_no_message_crosses_sets():
    assert len(SHIPPED) >= 3
    assert leaks({p.stem: load(p) for p in SHIPPED}) == []


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_order_id_appears_in_its_message(path):
    for e in load(path):
        assert e.order_id is None or e.order_id in e.message, e


@pytest.mark.parametrize("raw,name,n", [("train", "train-v1", 102), ("valid", "valid", 12), ("test", "dev", 48)])
def test_trial_files_converted_without_change(raw, name, n):
    want = []
    for line in (ROOT / "trial/raw" / f"{raw}.txt").read_text().splitlines():
        intent, oid, urg, message = line.split("|", 3)
        want.append((message, intent, None if oid == "-" else oid, {"h": "high", "n": "normal"}[urg]))
    got = [(e.message, e.intent, e.order_id, e.urgency) for e in load(ROOT / "data" / f"{name}.jsonl")]
    assert len(want) == n and got[:n] == want


def test_check_command_fails_on_a_leak(tmp_path, capsys):
    from tuney.cli import main
    for name, id, msg in [("train", "a", "Please cancel order 1083."), ("dev", "b", "please cancel order 4477")]:
        (tmp_path / f"{name}.jsonl").write_text(
            json.dumps({**GOOD, "id": id, "message": msg, "order_id": None}) + "\n")
    assert main(["data", "check", "--dir", str(tmp_path)]) == 1
    assert "LEAK" in capsys.readouterr().out


def test_check_command_fails_when_there_is_nothing_to_check(tmp_path, capsys):
    from tuney.cli import main
    assert main(["data", "check", "--dir", str(tmp_path)]) == 1
    assert "no data files" in capsys.readouterr().out


def test_set_sizes_and_mix():
    dev, final = (balance(load(ROOT / "data" / f"{n}.jsonl")) for n in ("dev", "final"))
    assert dev["n"] == 98 and final["n"] == 150
    assert set(final["intent"].values()) == {25}
    assert final["urgency"]["high"] >= 45 and final["no_order_id"] == 60


@pytest.mark.parametrize("char", ["\u2028", "\u0085"])
def test_unusual_line_characters_in_a_message_are_kept(tmp_path, char):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({**GOOD, "message": f"a{char}b"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert load(p)[0].message == f"a{char}b"


def test_the_fresh_test_set_has_the_planned_shape():
    xs = load(ROOT / "data" / "final2.jsonl")
    b = balance(xs)
    assert b["n"] == 100 and b["urgency"]["high"] == 35
    assert b["intent"] == {"damaged_item": 22, "product_question": 18, **{i: 15 for i in (
        "order_status", "return_request", "wrong_item", "cancel_order")}}
    danger = set((ROOT / "data" / "final2-danger.txt").read_text().split())
    assert len(danger) == 20 and danger <= {e.id for e in xs if e.urgency == "high"}
