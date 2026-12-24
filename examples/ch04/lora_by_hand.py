"""LoRA on a table of 12 numbers, then the same sums for the real model."""

import numpy as np

from tuney.tiny.lora import LoraTable

np.set_printoptions(precision=2, suppress=True)
frozen = np.array([[2.0, 0, 1, 0], [0, 1, 0, 3], [1, 1, 0, 0]])
wanted = frozen + np.outer([1.0, 0, -1], [0.0, 2, 0, 1])  # what we'd like the table to become

table = LoraTable(frozen, rank=1, scale=1.0, seed=0)
inputs = np.eye(4)
answers = inputs @ wanted.T
print(f"frozen numbers: {table.frozen.size}, trainable: {table.trainable}")
print("change before training:\n", table.merged() - frozen)
done = 0
for stop in (0, 10, 50, 200):
    for _ in range(stop - done):
        table.step(inputs, answers, rate=0.1)
    done = stop
    print(f"step {stop:>3}: loss {table.loss(inputs, answers):.4f}")
print("up:  ", table.up.ravel(), "\ndown:", table.down.ravel())
print("change after training:\n", table.merged() - frozen + 0.0)
print("frozen table untouched:", np.array_equal(table.frozen, frozen))

print("\nThe real model: rank 8, in the last 8 of its 28 layers")
total = 0
for name, wide, tall in [("q", 1024, 2048), ("k", 1024, 1024), ("v", 1024, 1024), ("o", 2048, 1024),
                         ("gate", 1024, 3072), ("up", 1024, 3072), ("down", 3072, 1024)]:
    small = 8 * (wide + tall)
    total += small
    print(f"  {name:>4}: {wide * tall:>9,} frozen, {small:>6,} trainable")
print(f"  one layer {total:,}, eight layers {8 * total:,}")
