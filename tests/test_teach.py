import json

import pytest

from tuney import cli, teach
from tuney.data import Example
from tuney.data.mixes import load_mix
from tuney.models import FakeModel
from tuney.train import chat_rows


def said(intent="order_status", order_id=None, urgency="normal"):
    return json.dumps({"intent": intent, "order_id": order_id, "urgency": urgency})


X = Example("a", "Where is 1042?", "order_status", "1042", "normal")


def test_the_word_null_becomes_a_real_null_and_nothing_else_is_repaired():
    assert teach.read_label("Where is it?", said(order_id="null"))["order_id"] is None
    assert teach.read_label("Where is it?", said(order_id="None"))["order_id"] is None
    assert teach.read_label("Where is it?", said(intent="refund")) is None
    assert teach.read_label("Where is it?", said(order_id="99")) is None


@pytest.mark.parametrize("junk", ["", "sorry", "[]", "null", "{", '{"intent": ["a"], "order_id": {}, "urgency": 1}'])
def test_junk_is_no_label(junk):
    assert teach.read_label("Where is it?", junk) is None


def test_doubtful_when_unusable_or_when_the_two_answers_differ():
    a, b = said(order_id="1042"), said(order_id="1042", urgency="high")
    assert teach.doubt(X, a, a) is None
    assert "differ" in teach.doubt(X, a, b)
    assert "unusable" in teach.doubt(X, "junk", a)
    assert "differ" in teach.doubt(X, a, "junk")


def test_three_ways_to_label_the_same_messages():
    xs = [X, Example("b", "Cancel 7", "cancel_order", "7", "normal"), Example("c", "hm", "order_status", None, "normal")]
    good = said(order_id="1042")
    first = {"a": good, "b": said("return_request", "7"), "c": "junk"}
    second = {"a": good, "b": said("cancel_order", "7"), "c": "junk"}
    raw, dropped = teach.relabel(xs, first, second, fix=False)
    assert [(e.id, e.intent) for e in raw] == [("a", "order_status"), ("b", "return_request")] and dropped == ["c"]
    fixed, dropped = teach.relabel(xs, first, second, fix=True)
    assert fixed == xs and dropped == []


def test_an_unusable_first_answer_falls_back_to_the_second():
    raw, _ = teach.relabel([X], {"a": "junk"}, {"a": said("wrong_item", "1042")}, fix=False)
    assert raw[0].intent == "wrong_item"


def test_teacher_mixes_keep_messages_and_order():
    ours = load_mix("v2-urgent")
    for name in ("teacher", "teacher-fixed"):
        got = load_mix(name)
        kept = {e.id for e in got}
        assert [e.message for e in got] == [e.message for e in ours if e.id in kept]
        assert len(chat_rows(got)) == len(got)


def test_teach_command_saves_both_answers_and_carries_on(tmp_path, monkeypatch, capsys):
    n = len(load_mix("v2-urgent"))
    fake = FakeModel([(said(), "stop")] * n + [(said(), "stop")] * n)
    monkeypatch.setattr(cli, "open_model", lambda *a: fake)
    assert cli.main(["teach", "--runs", str(tmp_path)]) == 0
    assert "shop" in fake.seen[0][0]["content"] and "Labelling rules" in fake.seen[-1][0]["content"]
    assert len(fake.seen[0]) == 14 and len(fake.seen[-1]) == 2
    monkeypatch.setattr(cli, "open_model", lambda *a: FakeModel([]))
    assert cli.main(["teach", "--runs", str(tmp_path)]) == 0
    capsys.readouterr()
    assert cli.main(["teach-report", "--runs", str(tmp_path)]) == 0
    assert "264" in capsys.readouterr().out
