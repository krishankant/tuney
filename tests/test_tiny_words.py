import math

import numpy as np
import pytest

from tuney.data import Example, load_set
from tuney.tiny.words import WordModel, loss, train


def ex(text, urgency):
    return Example("x", text, "order_status", None, urgency)


XS = [ex("we leave tomorrow", "high"), ex("no rush at all", "normal"), ex("tomorrow please", "high")]


def test_before_training_every_message_is_a_coin_toss():
    m = WordModel(XS)
    assert m.chance("we leave tomorrow") == 0.5
    assert loss(m, XS) == pytest.approx(math.log(2))


def test_one_step_by_hand():
    # One message, one known word. Chance 0.5, so each weight moves by rate x (1 - 0.5).
    xs = [ex("tomorrow", "high")]
    m = WordModel(xs)
    m.step(xs, rate=1.0)
    assert m.weight("tomorrow") == 0.5 and m.bias == 0.5
    assert m.chance("tomorrow") == pytest.approx(1 / (1 + math.exp(-1)))


def test_the_slope_matches_nudging_each_weight():
    m = WordModel(XS)
    m.step(XS, 0.7)
    slope = m.slope(XS)
    for i in range(len(m.weights)):
        before, m.weights[i] = m.weights[i], m.weights[i] + 1e-6
        up = loss(m, XS)
        m.weights[i] = before - 1e-6
        down = loss(m, XS)
        m.weights[i] = before
        assert slope[i] == pytest.approx((up - down) / 2e-6, abs=1e-6)


def test_words_never_seen_in_training_are_ignored():
    m = WordModel(XS)
    train(m, XS, rate=1, steps=20)
    assert m.chance("zebra") == m.chance("") and m.weight("zebra") == 0


def test_case_punctuation_and_repeats_do_not_matter():
    m = WordModel(XS)
    train(m, XS, rate=1, steps=20)
    assert m.chance("TOMORROW, tomorrow!") == m.chance("tomorrow")


def test_very_large_scores_do_not_overflow():
    m = WordModel(XS)
    m.weights[:] = 1e4
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert loss(m, XS) == pytest.approx(1e4 * 5 / 3)  # only "no rush at all" is wrong: 4 words + bias
        assert m.chance("we leave tomorrow") == 1.0


def test_on_the_course_data_it_learns_then_memorises_and_a_big_rate_jumps_about():
    tr, dev = load_set("train-v1"), load_set("dev")
    m = WordModel(tr)
    losses = [loss(m, tr)]
    for _ in range(300):
        m.step(tr, 1.0)
        losses.append(loss(m, tr))
    assert all(b < a for a, b in zip(losses, losses[1:]))
    at_300 = loss(m, dev)
    train(m, tr, rate=1.0, steps=2700)
    assert loss(m, tr) < losses[-1] and loss(m, dev) > at_300
    wild = WordModel(tr)
    wild.step(tr, 30.0)
    assert loss(wild, tr) > losses[0]


def test_training_in_one_go_equals_training_step_by_step():
    a, b = WordModel(XS), WordModel(XS)
    train(a, XS, rate=0.5, steps=7)
    for _ in range(7):
        b.step(XS, 0.5)
    assert np.array_equal(a.weights, b.weights)
