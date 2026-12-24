"""A labeller that learns nothing: it copies the label of the most similar message it has seen."""

from __future__ import annotations

import json
import re

from ..grade import Reply
from . import Example
from .check import similarity


class Copycat:
    def __init__(self, examples: list[Example]):
        if not examples:
            raise ValueError("Copycat needs some examples to copy from")
        self.examples = list(examples)

    def label(self, message: str) -> dict:
        nearest = max(self.examples, key=lambda e: similarity(message, e.message))  # a tie goes to the earlier one
        number = re.search(r"\b\d{4}\b", message)  # Kestrel's order numbers have four digits
        return {**nearest.label, "order_id": number.group() if number else None}

    def replies(self, examples: list[Example]) -> list[Reply]:
        return [Reply(e.id, json.dumps(self.label(e.message)), "stop", 0.0) for e in examples]
