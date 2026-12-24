from collections import Counter

import pytest

from tuney.data import INTENTS, load_set
from tuney.data.mixes import load_mix


def shape(xs):
    return Counter((e.intent, e.urgency) for e in xs)


def test_v1_is_the_first_training_file():
    assert load_mix("v1") == load_set("train-v1")


@pytest.mark.parametrize("name,urgent,normal", [("v2-same", 9, 36), ("v2-urgent", 18, 27)])
def test_each_mix_has_its_planned_shape(name, urgent, normal):
    xs = load_mix(name)
    assert shape(xs) == {(i, u): n for i in INTENTS for u, n in (("high", urgent), ("normal", normal))}
    assert len({e.id for e in xs}) == len(xs) == 270
    assert {e.id for e in load_mix("v1")} <= {e.id for e in xs}


def test_the_same_share_of_urgent_messages_as_v1():
    share = lambda xs: sum(e.urgency == "high" for e in xs) / len(xs)
    assert share(load_mix("v2-same")) == 0.2 and share(load_mix("v1")) == pytest.approx(0.2, abs=0.005)
    assert share(load_mix("v2-urgent")) == 0.4


def test_an_unknown_mix_is_a_plain_message():
    with pytest.raises(ValueError, match="v2-urgent"):
        load_mix("v3")
