"""Read a label out of whatever text the model replied with."""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..data import FIELDS


@dataclass(frozen=True)
class Parsed:
    label: dict | None  # only the fields the reply gave; None if there was no usable JSON object
    clean: bool         # the reply was exactly the JSON we asked for, and nothing else


def as_label(value: object) -> dict | None:
    """The label fields of a JSON object. 1042 counts as "1042"; nothing else is tidied up."""
    if not isinstance(value, dict) or not set(value) & set(FIELDS):
        return None
    label = {k: value[k] for k in FIELDS if k in value}
    if type(label.get("order_id")) is int:
        label["order_id"] = str(label["order_id"])
    return label


def parse_reply(text: str) -> Parsed:
    decoder, start = json.JSONDecoder(), text.find("{")
    while start != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            value = None
        label = as_label(value)
        if label is not None:
            alone = not text[:start].strip() and not text[end:].strip()
            exact = set(value) == set(FIELDS) and (value["order_id"] is None or isinstance(value["order_id"], str))
            return Parsed(label, alone and exact)
        start = text.find("{", start + 1)
    return Parsed(None, False)
