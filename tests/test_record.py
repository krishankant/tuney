import pytest

from tuney.grade.record import why_unusable

GOOD = {"intent": "order_status", "order_id": "1042", "urgency": "high"}
TEXT = "Where is 1042? I leave tomorrow."


def test_a_good_record_has_no_problem():
    assert why_unusable(TEXT, GOOD) is None
    assert why_unusable("Where is it?", {**GOOD, "order_id": None}) is None


@pytest.mark.parametrize("label", [
    None, [], "x", {}, {"intent": "order_status"}, {**GOOD, "extra": 1}, {**GOOD, "intent": "refund"}, {**GOOD, "intent": ["a"]},
    {**GOOD, "urgency": None}, {**GOOD, "urgency": True}, {**GOOD, "order_id": 1042}, {**GOOD, "order_id": "null"},
    {**GOOD, "order_id": "1043"}, {**GOOD, "order_id": "104"}, {**GOOD, "order_id": "42"}, {**GOOD, "order_id": ""},
    {**GOOD, "order_id": "١٠٤٢"},
])
def test_anything_else_is_refused_with_a_reason(label):
    assert why_unusable(TEXT, label)
