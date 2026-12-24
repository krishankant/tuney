import json
from pathlib import Path

import pytest

from tuney.data import Example, load
from tuney.grade import Reply, constant_baseline, correct, paired, parse_reply, score, wilson

ROOT = Path(__file__).parents[1]
GOOD = '{"intent":"cancel_order","order_id":"1042","urgency":"high"}'
LABEL = {"intent": "cancel_order", "order_id": "1042", "urgency": "high"}


def ex(id, intent="cancel_order", order_id="1042", urgency="high"):
    return Example(id, "Cancel 1042", intent, order_id, urgency)


def rep(id, text=GOOD, finish="stop"):
    return Reply(id, text, finish, 0.1)


@pytest.mark.parametrize("text,clean", [
    (GOOD, True),
    (f"  {GOOD}\n", True),
    (f"```json\n{GOOD}\n```", False),
    ('Sure! {"intent":"cancel_order","order_id":1042,"urgency":"high","note":{"a":1}} Done.', False),
    ('{"intent":"cancel_order","order_id":1042,"urgency":"high"}', False),
    ("Use {this}: " + GOOD, False),
])
def test_usable_replies_are_read(text, clean):
    p = parse_reply(text)
    assert p.label == LABEL and p.clean is clean


@pytest.mark.parametrize("text", ["", "[]", "null", '"high"', '{"intent": "cancel', "I can't help", "{" * 5000])
def test_unusable_replies_score_zero_and_never_raise(text):
    assert parse_reply(text).label is None
    s = score([ex("a")], [rep("a", text)])
    assert (s.all_three, s.intent, s.order_id, s.urgency, s.unreadable) == (0, 0, 0, 0, 1)


@pytest.mark.parametrize("change", [{"urgency": "High"}, {"urgency": ["high"]}, {"intent": None},
                                    {"order_id": True}, {"order_id": "null"}, {"order_id": 1042.0}, {"order_id": ""}])
def test_nearly_right_is_wrong(change):
    s = score([ex("a")], [rep("a", json.dumps({**LABEL, **change}))])
    assert s.all_three == 0 and s.unreadable == 0


def test_a_missing_order_id_is_not_the_same_as_null():
    s = score([ex("a", order_id=None)], [rep("a", '{"intent":"cancel_order","urgency":"high"}')])
    assert s.order_id == 0


@pytest.mark.parametrize("replies", [[], [rep("a"), rep("b")], [rep("a"), rep("a")]])
def test_missing_extra_or_repeated_reply_is_refused(replies):
    with pytest.raises(ValueError, match="'[ab]'"):
        score([ex("a")], replies)


def test_scores_do_not_depend_on_reply_order():
    s = score([ex("a"), ex("b", urgency="normal")], [rep("b"), rep("a")])
    assert (s.all_three, s.urgency) == (1, 1)


def test_always_normal_shows_zero_urgent_caught():
    xs = [ex("a"), ex("b", urgency="normal"), ex("c", urgency="normal")]
    s = score(xs, [rep(e.id, GOOD.replace("high", "normal")) for e in xs])
    assert (s.urgency, s.urgent_caught, s.urgent_total, s.false_alarms) == (2, 0, 1, 0)


def test_false_alarms_are_counted():
    assert score([ex("a", urgency="normal")], [rep("a")]).false_alarms == 1


def test_cut_off_replies_are_counted():
    s = score([ex("a"), ex("b")], [rep("a", '{"intent": "can', "length"), rep("b")])
    assert (s.cut_off, s.n) == (1, 2)


def test_confusion_counts_real_against_answered():
    xs = [ex("a"), ex("b"), ex("c")]
    s = score(xs, [rep("a"), rep("b", GOOD.replace("cancel_order", "return_request")), rep("c", "")])
    assert s.confusion == {("cancel_order", "cancel_order"): 1, ("cancel_order", "return_request"): 1,
                           ("cancel_order", "(none)"): 1}


def test_an_invented_intent_is_shown_as_other():
    s = score([ex("a")], [rep("a", GOOD.replace("cancel_order", "refund"))])
    assert s.confusion == {("cancel_order", "(other)"): 1}


def test_constant_baseline_uses_the_commonest_values():
    xs = [ex("a"), ex("b", urgency="normal"), ex("c", "wrong_item", None, "normal"), ex("d", "wrong_item", None, "normal"),
          ex("e", "wrong_item", None, "normal")]
    s = constant_baseline(xs)
    assert (s.all_three, s.intent, s.order_id, s.urgency, s.urgent_caught) == (3, 3, 3, 4, 0)


def test_wilson_matches_known_values():
    lo, hi = wilson(29, 48)
    assert (round(lo, 2), round(hi, 2)) == (0.46, 0.73)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_paired_counts_disagreements():
    p = paired([True] * 3 + [False] * 2, [True] + [False] * 4)
    assert (p.only_a, p.only_b, p.p) == (2, 0, 0.5)
    assert paired([True], [True]).p == 1.0
    with pytest.raises(ValueError):
        paired([True], [])


TRIAL = {"base-plain300": (8, 8), "base-few": (8, 8), "tuned": (29, 0), "llama3b-plain": (19, 10), "llama3b-few": (25, 10)}


def trial(name):
    xs = load(ROOT / "data/dev.jsonl")[:48]
    rows = json.loads((ROOT / f"trial/out-{name}.json").read_text())
    assert [r["msg"] for r in rows] == [e.message for e in xs]
    return xs, [rep(e.id, r["raw"]) for e, r in zip(xs, rows)]


@pytest.mark.parametrize("name", TRIAL)
def test_trial_scores_are_reproduced(name):
    s = score(*trial(name))
    assert (s.all_three, s.urgent_caught) == TRIAL[name]


def test_trial_comparison_is_reproduced():
    p = paired(correct(*trial("tuned")), correct(*trial("llama3b-few")))
    assert (p.only_a, p.only_b, round(p.p, 4)) == (14, 10, 0.5413)


def test_scores_by_intent_cover_every_message_once():
    from tuney.data import load_set
    from tuney.grade import by_intent, constant_baseline
    xs = load_set("dev")
    replies = [Reply(e.id, json.dumps({**e.label, "urgency": "normal"}), "stop", 0.1) for e in xs]
    parts = by_intent(xs, replies)
    assert sum(s.n for s in parts.values()) == len(xs)
    assert sum(s.urgent_total for s in parts.values()) == constant_baseline(xs).urgent_total
    for intent, s in parts.items():
        assert s.n == sum(e.intent == intent for e in xs)
        assert (s.intent, s.urgent_caught, s.all_three) == (s.n, 0, s.n - s.urgent_total)
