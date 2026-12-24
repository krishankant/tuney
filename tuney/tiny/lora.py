"""LoRA on one small table of weights, written out by hand."""

from __future__ import annotations

import numpy as np


class LoraTable:
    """A frozen table plus a trainable change, stored as two thin tables: scale x up x down."""

    def __init__(self, frozen: np.ndarray, rank: int, scale: float, seed: int):
        rows, columns = frozen.shape
        self.frozen, self.scale = frozen.copy(), scale
        self.down = np.random.default_rng(seed).normal(size=(rank, columns)) / np.sqrt(rank)
        self.up = np.zeros((rows, rank))  # all zeros, so at the start nothing changes

    @property
    def trainable(self) -> int:
        return self.down.size + self.up.size

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.frozen @ x + self.scale * (self.up @ (self.down @ x))

    def merged(self) -> np.ndarray:
        """One ordinary table with the change added in."""
        return self.frozen + self.scale * self.up @ self.down

    def loss(self, xs: np.ndarray, ys: np.ndarray) -> float:
        """Average squared miss. One example per row."""
        return float(np.mean(np.sum((xs @ self.merged().T - ys) ** 2, axis=1)))

    def slopes(self, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        whole = 2 * (xs @ self.merged().T - ys).T @ xs / len(xs)  # the slope for the full table
        return self.scale * self.up.T @ whole, self.scale * whole @ self.down.T

    def step(self, xs: np.ndarray, ys: np.ndarray, rate: float) -> None:
        down, up = self.slopes(xs, ys)
        self.down -= rate * down
        self.up -= rate * up
