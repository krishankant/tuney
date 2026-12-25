"""Can software act on this record? Checks everything that can be checked without knowing the right answer."""

from __future__ import annotations

import re

from ..data import FIELDS, INTENTS, URGENCIES


def why_unusable(message: str, label: object) -> str | None:
    """What is wrong with the record, or None. It can still be the wrong intent or urgency."""
    if not isinstance(label, dict) or set(label) != set(FIELDS):
        return "not a record with exactly " + ", ".join(FIELDS)
    for field, allowed in (("intent", INTENTS), ("urgency", URGENCIES)):
        if not isinstance(label[field], str) or label[field] not in allowed:
            return f"unknown {field}"
    number = label["order_id"]
    if number is None:
        return None
    if not (isinstance(number, str) and number.isascii() and number.isdigit()):
        return "the order number isn't digits"
    if not re.search(rf"(?<!\d){number}(?!\d)", message):
        return "the order number isn't in the message"
    return None
