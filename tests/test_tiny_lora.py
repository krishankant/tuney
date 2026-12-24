import numpy as np
import pytest

from tuney.tiny.lora import LoraTable

W = np.arange(12.0).reshape(3, 4)


def test_it_starts_out_unchanged():
    t = LoraTable(W, rank=2, scale=2.0, seed=0)
    x = np.array([1.0, -2, 3, 0.5])
    assert np.array_equal(t(x), W @ x)


def test_training_never_touches_the_frozen_weights():
    t = LoraTable(W, rank=1, scale=1.0, seed=0)
    xs = np.eye(4)
    t.step(xs, xs @ (W + 1).T, rate=0.1)
    assert np.array_equal(t.frozen, np.arange(12.0).reshape(3, 4)) and not np.array_equal(t.merged(), W)


def test_the_slopes_match_nudging_each_number():
    rng = np.random.default_rng(1)
    xs, ys = rng.normal(size=(5, 4)), rng.normal(size=(5, 3))
    t = LoraTable(W, rank=2, scale=3.0, seed=0)
    t.up += rng.normal(size=t.up.shape)
    for part, slope in zip((t.down, t.up), t.slopes(xs, ys)):
        for i in np.ndindex(part.shape):
            keep, part[i] = part[i], part[i] + 1e-5
            high = t.loss(xs, ys)
            part[i] = keep - 1e-5
            low = t.loss(xs, ys)
            part[i] = keep
            assert slope[i] == pytest.approx((high - low) / 2e-5, rel=1e-4, abs=1e-4)


def test_merged_gives_the_same_answers():
    t = LoraTable(W, rank=2, scale=2.0, seed=0)
    t.up += 1
    x = np.array([1.0, 2, 3, 4])
    assert t(x) == pytest.approx(t.merged() @ x)


def test_sizes():
    t = LoraTable(np.zeros((100, 200)), rank=4, scale=1.0, seed=0)
    assert (t.frozen.size, t.trainable) == (20_000, 1_200)


def test_rank_one_can_learn_a_rank_one_change_but_not_a_rank_two_one():
    xs = np.eye(4)
    one = np.outer([1.0, 2, 3], [1.0, 0, -1, 0])
    two = one + np.outer([1.0, -1, 0], [0, 3.0, 0, 0])
    left = {}
    for name, change in (("one", one), ("two", two)):
        t = LoraTable(W, rank=1, scale=1.0, seed=0)
        for _ in range(3000):
            t.step(xs, xs @ (W + change).T, rate=0.05)
        left[name] = t.loss(xs, xs @ (W + change).T)
    assert left["one"] < 1e-6 < 0.1 < left["two"]
