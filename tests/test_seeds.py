from dataclasses import replace

import pytest

from tuney.data import Example
from tuney.grade import Reply, score
from tuney.grade.seeds import choose, middle_seed, usually

XS = [Example("a", "m", "order_status", None, "high")]
BASE = score(XS, [Reply("a", "{}", "stop", 0.0)])


def s(right, caught):
    return replace(BASE, n=98, all_three=right, urgent_caught=caught, urgent_total=23)


def test_the_middle_seed_not_the_best_one():
    assert middle_seed([s(50, 0), s(70, 0), s(60, 0)]) == 2
    assert middle_seed([s(60, 0), s(60, 0), s(50, 0)]) == 0  # a tie goes to the earlier seed


def test_a_mix_that_misses_urgent_messages_loses_to_one_that_does_not():
    runs = {"high-score": [s(80, 5)] * 3, "fixed": [s(60, 18), s(61, 19), s(62, 17)]}
    assert choose(runs, urgent_needed=18) == ("fixed", 1, {"high-score": False, "fixed": True})


def test_among_fixed_mixes_the_highest_average_wins():
    runs = {"x": [s(60, 20)] * 3, "y": [s(50, 20), s(66, 20), s(67, 20)]}
    assert choose(runs, urgent_needed=18)[0] == "y"


def test_if_none_is_fixed_the_highest_average_wins_and_it_says_so():
    mix, _, fixed = choose({"x": [s(60, 2)] * 3, "y": [s(61, 1)] * 3}, urgent_needed=18)
    assert mix == "y" and not any(fixed.values())


def test_the_average_has_to_reach_the_bar_exactly():
    assert choose({"x": [s(60, 18)] * 3}, urgent_needed=18)[2] == {"x": True}
    assert choose({"x": [s(60, 18), s(60, 18), s(60, 17)]}, urgent_needed=18)[2] == {"x": False}


def test_usually_means_at_least_two_of_three():
    assert usually([[True, True, False], [True, False, False], [False, True, False]]) == [True, True, False]
    with pytest.raises(ValueError):
        usually([[True], [True, False], [True]])
