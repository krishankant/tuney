"""A model small enough to read: one number per word, trained by hand to spot urgent messages."""

from __future__ import annotations

import re

import numpy as np

from ..data import Example


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", text.lower()))


class WordModel:
    """Adds up the weights of a message's words, and turns the total into a chance of "urgent"."""

    def __init__(self, examples: list[Example]):
        self.index = {w: i for i, w in enumerate(sorted(set().union(*(words(e.message) for e in examples))))}
        self.weights = np.zeros(len(self.index) + 1)  # the last one is added to every message

    @property
    def bias(self) -> float:
        return float(self.weights[-1])

    def weight(self, word: str) -> float:
        return float(self.weights[self.index[word]]) if word in self.index else 0.0

    def table(self, texts: list[str]) -> np.ndarray:
        """One row per message: 1 for each word it contains, and a final 1."""
        out = np.zeros((len(texts), len(self.weights)))
        out[:, -1] = 1
        for row, text in zip(out, texts):
            row[[self.index[w] for w in words(text) if w in self.index]] = 1
        return out

    def scores(self, texts: list[str]) -> np.ndarray:
        return self.table(texts) @ self.weights

    def chance(self, text: str) -> float:
        return float(squash(self.scores([text]))[0])

    def slope(self, examples: list[Example]) -> np.ndarray:
        """For each weight: how fast the loss rises if that weight goes up."""
        return self.slope_from(self.table([e.message for e in examples]), answers(examples))

    def slope_from(self, table: np.ndarray, right: np.ndarray) -> np.ndarray:
        miss = squash(table @ self.weights) - right
        return table.T @ miss / len(right)

    def step(self, examples: list[Example], rate: float) -> None:
        self.weights -= rate * self.slope(examples)


def squash(score: np.ndarray) -> np.ndarray:
    """Any number to a chance between 0 and 1. 0 becomes 0.5."""
    return np.exp(-np.logaddexp(0, -score))


def answers(examples: list[Example]) -> np.ndarray:
    return np.array([e.urgency == "high" for e in examples], dtype=float)


def loss(model: WordModel, examples: list[Example]) -> float:
    """The average surprise: -log of the chance the model gave the right answer."""
    score = model.scores([e.message for e in examples])
    return float(np.mean(np.logaddexp(0, score) - answers(examples) * score))


def train(model: WordModel, examples: list[Example], rate: float, steps: int) -> None:
    """Many steps. The table of words never changes, so it is built once."""
    table, right = model.table([e.message for e in examples]), answers(examples)
    for _ in range(steps):
        model.weights -= rate * model.slope_from(table, right)
