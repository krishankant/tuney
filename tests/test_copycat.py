import pytest

from tuney.data import Example
from tuney.data.copycat import Copycat

A = Example("a", "Please cancel order 1083.", "cancel_order", "1083", "normal")
B = Example("b", "The zip on my tent broke and we leave tomorrow", "damaged_item", None, "high")


def test_an_exact_copy_returns_its_own_label():
    assert Copycat([A, B]).label(B.message) == B.label


def test_the_order_id_comes_from_the_new_message():
    assert Copycat([A, B]).label("please cancel order 4477")["order_id"] == "4477"
    assert Copycat([A, B]).label("please cancel my order")["order_id"] is None


def test_a_price_or_size_is_not_an_order_id():
    assert Copycat([A]).label("cancel the 60 litre one for £300")["order_id"] is None


def test_ties_go_to_the_earlier_example():
    twin = Example("t", A.message, "wrong_item", "1083", "high")
    assert Copycat([twin, A]).label(A.message)["intent"] == "wrong_item"
    assert Copycat([A, twin]).label(A.message)["intent"] == "cancel_order"


def test_no_examples_is_refused():
    with pytest.raises(ValueError, match="examples"):
        Copycat([])


def test_it_answers_in_the_form_the_grader_reads():
    from tuney.grade import score
    assert score([A, B], Copycat([A, B]).replies([A, B])).all_three == 2
