"""The instructions every setup gets. Unchanged from the trial, so results stay comparable."""

from __future__ import annotations

import json

from .data import DATA, Example, load

SYSTEM = (
    "Read the customer's message to an outdoor shop. Reply with only one JSON object with these keys:\n"
    '"intent": one of order_status (where is it, delivery), return_request (return, refund or exchange), '
    "damaged_item (broken or faulty), wrong_item (received something different), "
    "product_question (question about a product), cancel_order (stop an order).\n"
    '"order_id": the order number as a string, or null if the message has none.\n'
    '"urgency": "high" if the message gives a deadline within days or a safety risk, otherwise "normal".'
)
SHOT_IDS = ("t1-001", "t1-019", "t1-037", "t1-059", "t1-069", "t1-089")  # one per intent, two of them urgent


def fixed_shots() -> list[Example]:
    """The six worked examples for the "few" setups. Always the same, always from the training file."""
    by_id = {e.id: e for e in load(DATA / "train-v1.jsonl")}
    return [by_id[i] for i in SHOT_IDS]


def messages(text: str, shots: list[Example]) -> list[dict]:
    out = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        out += [{"role": "user", "content": s.message}, {"role": "assistant", "content": json.dumps(s.label)}]
    return out + [{"role": "user", "content": text}]
