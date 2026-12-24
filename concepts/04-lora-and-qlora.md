# 04 · LoRA and QLoRA

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [03 How training works](03-how-training-works.md)** · **Next: [05 Did it work? →](05-did-it-work.md)**

---

Our small model has 596 million weights. Training all of them needs a lot of memory, and gives you a second complete copy of the model to store. LoRA trains a small add-on instead and leaves the model alone. In this chapter you build one by hand for a table of 12 numbers, work out exactly how big the real one is, and then train it: 102 messages, about a minute and a half on a laptop.

The first half runs on any computer. The real training run needs an Apple Silicon Mac, but its results are saved with the course.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Frozen** | Weights that training is not allowed to change. | `frozen` in `tuney/tiny/lora.py` |
| **LoRA** | Low-rank adaptation: learn a change to the weights, stored as two thin tables. | `LoraTable` |
| **Rank** | How thin those tables are. Higher rank means more numbers and more complicated changes. | `rank=8` |
| **Adapter** | The file with the trained change. It only works with the model it was trained on. | `adapters/ch04-v1/` |
| **Quantised** | Stored with fewer bits per number: smaller, slightly less exact. | the “4bit” in the model's name |
| **QLoRA** | LoRA on top of a quantised model. | our whole setup |
| **Seed** | The starting point for a run's random choices. The same seed gives the same run. | `--seed 0` |

## 1. The idea in one sentence

**Keep the big model exactly as it is, and train a small table of corrections that's added to its answers along the way.**

## 2. An analogy: notes on tracing paper

You have an expensive printed map and want to mark a new footpath. You could reprint the whole map. Or you could lay tracing paper on top and draw the path on that. The map isn't touched, the tracing paper is cheap, and you can keep one sheet for walkers and another for cyclists.

**Where the analogy breaks:** tracing paper lets you draw anything, anywhere. A LoRA adapter can only make changes with a simple pattern, because it has far fewer numbers than the table it's correcting. For one narrow job that's usually enough. For a big change it may not be.

## 3. The generic architecture

```mermaid
flowchart LR
    X[Numbers<br/>coming in] --> W[Frozen table<br/>2,097,152 numbers]
    X --> D[down<br/>1024 → 8]
    D --> U[up<br/>8 → 2048]
    W --> P((+))
    U -->|× scale| P
    P --> Y[Numbers<br/>going out]
```

*In words:* every number coming in goes two ways. The main path is the original, frozen table. The side path squeezes the input down to 8 numbers and stretches it out again. The two results are added. Training only changes the two thin tables on the side path, `down` and `up`.

This happens inside every table of the last eight layers of the model.

## 4. A real example: one model on your phone, many adapters

In 2024 Apple described how its on-device model, of about 3 billion parameters, serves many features. It doesn't ship one tuned model per feature. It ships one base model and a set of LoRA adapters: "By fine-tuning only the adapter layers, the original parameters of the base pre-trained model remain unchanged, preserving the general knowledge of the model while tailoring the adapter layers to support specific tasks."

The size is what makes that possible. For that model, "the parameters for a rank 16 adapter typically require 10s of megabytes", so adapters can be loaded and swapped while the phone is in use.

The original LoRA paper makes the same point about GPT-3. With a small rank, the file to save shrinks from 350 GB to 35 MB.

## 5. Tutorial

### LoRA on 12 numbers

A model's tables turn one list of numbers into another. Ours has 3 rows and 4 columns: 12 numbers, all frozen. We want it to behave like a slightly different table, without touching it.

With rank 1, `down` has 1 × 4 numbers and `up` has 3 × 1, so 7 are trainable. That saves little here, but thin tables grow slowly: for a table of 1,024 by 2,048, rank 8 needs 8 × (1,024 + 2,048) = 24,576 numbers instead of 2,097,152.

```python title="tuney/tiny/lora.py"
    def __init__(self, frozen: np.ndarray, rank: int, scale: float, seed: int):
        rows, columns = frozen.shape
        self.frozen, self.scale = frozen.copy(), scale
        self.down = np.random.default_rng(seed).normal(size=(rank, columns)) / np.sqrt(rank)
        self.up = np.zeros((rows, rank))  # all zeros, so at the start nothing changes
```

`up` starts as all zeros. The correction is `up` times `down`, and anything times zero is zero, **so before training the model behaves exactly as it did.** `down` starts with random numbers. If both were zero, neither would have a slope to follow and nothing would ever be learnt.

```python title="tuney/tiny/lora.py"
    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.frozen @ x + self.scale * (self.up @ (self.down @ x))

    def merged(self) -> np.ndarray:
        """One ordinary table with the change added in."""
        return self.frozen + self.scale * self.up @ self.down
```

```bash
uv run python examples/ch04/lora_by_hand.py
```

```text
frozen numbers: 12, trainable: 7
change before training:
 [[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]]
step   0: loss 2.5000
step  10: loss 2.4691
step  50: loss 0.0003
step 200: loss 0.0000
up:   [-1.21  0.    1.21] 
down: [ 0.   -1.65  0.   -0.83]
change after training:
 [[-0.  2. -0.  1.]
 [ 0.  0.  0.  0.]
 [ 0. -2.  0. -1.]]
frozen table untouched: True
```

**How to read it:**
- Before training, the change is all zeros.
- The loss barely moves for ten steps. While `up` is close to zero, `down` has almost no slope to follow, so only half of the adapter is really learning. Then it falls quickly.
- After training, the change is exactly the one we wanted: 2 and 1 added in the first row, and the same taken away in the third.

**Check one number by hand.** The change in row 1, column 2 is `up`'s first number times `down`'s second: −1.21 × −1.65 = 2.0. Row 1, column 4: −1.21 × −0.83 = 1.0. Seven numbers are enough because the wanted change has a simple pattern: the third row is the first one, times −1. If each row needed its own unrelated change, rank 1 couldn't do it. A test in `tests/test_tiny_lora.py` shows it failing.

### The same sums for the real model

```text
The real model: rank 8, in the last 8 of its 28 layers
     q: 2,097,152 frozen, 24,576 trainable
     k: 1,048,576 frozen, 16,384 trainable
     v: 1,048,576 frozen, 16,384 trainable
     o: 2,097,152 frozen, 24,576 trainable
  gate: 3,145,728 frozen, 32,768 trainable
    up: 3,145,728 frozen, 32,768 trainable
  down: 3,145,728 frozen, 32,768 trainable
  one layer 180,224, eight layers 1,441,792
```

Our adapter has **1,441,792** trainable numbers. The model has 596,049,920, so that's 0.24%: about one number in 413. The training program prints the same: `Trainable parameters: 0.242% (1.442M/596.050M)`.

Each is stored in 4 bytes, so the file should be 1,441,792 × 4 = 5,767,168 bytes. The real one is 5,779,080. The rest is a list of names and shapes.

### What the Q adds

Our model is also quantised. Normally each weight takes 16 bits. Here each takes 4, which leaves only 16 possible values. So weights are handled in groups of 64, and each group stores its own lowest value and step size.

**A tiny example.** Say a group runs from −0.80 to 0.70. That's a range of 1.5, split into 15 steps of 0.10. The weight 0.234 becomes step number 10, which reads back as −0.80 + 10 × 0.10 = 0.20. It's off by 0.034, and takes a quarter of the space.

The model's weights shrink to 335 MB instead of about 1.2 GB. Small errors like that one don't matter much in a frozen model. But training makes tiny nudges, far smaller than one step of 0.10, and they would be rounded away. So QLoRA keeps the frozen weights in 4 bits and the adapter in full precision. The paper that introduced it found it could "finetune a quantized 4-bit model without any performance degradation" on their tests.

### The real run

```bash
uv sync --extra mlx
bash examples/ch04/first_run.sh
```

```text
trained on 102 messages for 300 steps in 85 s, peak memory 0.78 GB
 step  training loss  validation loss
    0                           2.029
   50          0.253            0.155
  100          0.065            0.025
  150          0.071            0.056
  200          0.029            0.015
  250          0.016            0.023
  300          0.028            0.033
adapter: adapters/ch04-v1
```

**How to read it:**
- **The validation loss starts at 2.03.** The untrained model gives the right next token a chance of roughly 13%, averaged the way the loss does it.
- **By step 100 it's 0.025,** about 98%. Most of a record is the same every time (`{"intent": "`, and so on), and the model learns that part almost at once. So a tiny loss doesn't mean the labels are right. Only a few tokens in each answer are real decisions.
- **It wobbles after that:** 0.056, 0.015, 0.023, 0.033. With 12 validation messages, one hard message moves the average. We can't say from this whether step 200 or step 300 is better.
- **Memory peaked at 0.78 GB,** so this fits on an 8 GB Mac.

Everything that went into the run is saved next to the result, in `runs/train/ch04-v1.json`: the settings, the seed, a fingerprint of the data, every loss, and a fingerprint of the adapter. Six weeks from now, “which data was this trained on?” has an answer.

The same fingerprint is written into every file of replies the adapter produces. If someone retrains and saves over the old adapter, the lab refuses to mix the two.

**Is training repeatable?** We ran it twice with seed 0. The two adapters were identical, byte for byte, and so was every loss. Another machine or another version of the software may give slightly different numbers. The course ships its training records but not its adapters, so when you run the script it rebuilds the adapter and tells you whether yours is identical to ours. Your replies go to `my-runs/`, and ours stay in `runs/`.

### Is it any good?

```bash
uv run tuney score runs/ch01-small-zero.jsonl runs/ch01-big-few.jsonl runs/ch04-v1.jsonl
```

```text
set: dev
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer        4/98     2%-10%      17      42      75    0/23      0    0       
ch01-small-zero              18/98    12%-27%      36      54      52   17/23     29   15   0.69
ch01-big-few                 52/98    43%-63%      74      98      73   18/23     20    0   0.96
ch04-v1                      50/98    41%-61%      67      93      75    0/23      0    0   0.26
```

The small model went from 18 of 98 to **50**, within two of the much larger Llama 3.2 3B. It answers in 0.26 seconds instead of 0.96, no reply is cut off, and it needs no examples in the prompt. (Not all of that speed is the size of the model: its prompt is shorter, and the two models run in different programs, MLX and Ollama.) An adapter of 5.8 MB did that.

If we'd only printed the first column, we'd be celebrating. Look along the row before you turn the page. **What has gone badly wrong?**

## Self-check

1. A table has 1,000 rows and 1,000 columns. How many numbers does a rank 4 adapter for it have?
2. Why does `up` start at zero and `down` not?
3. You have five jobs for the same base model. What do you store with LoRA, and what would you store without it?

<details><summary>Answers</summary>

1. 4 × (1,000 + 1,000) = 8,000, instead of 1,000,000.
2. With `up` at zero the correction is zero, so training starts from the model you already trust. `down` has to be something other than zero, or there would be no slope and nothing would be learnt.
3. One base model and five small adapters. Without it, five complete models.

</details>

## Key terms

**Frozen** · **LoRA** · **rank** · **adapter** · **quantised** · **QLoRA** · **seed**

## Sources

- Hu and others, *LoRA: Low-Rank Adaptation of Large Language Models* (2021): <https://arxiv.org/abs/2106.09685>, full text: <https://ar5iv.labs.arxiv.org/html/2106.09685>
- Dettmers and others, *QLoRA: Efficient Finetuning of Quantized LLMs* (2023): <https://arxiv.org/abs/2305.14314>, full text: <https://ar5iv.labs.arxiv.org/html/2305.14314>
- Apple, *Introducing Apple's On-Device and Server Foundation Models* (2024): <https://machinelearning.apple.com/research/introducing-apple-foundation-models>
- `mlx-lm`, *Fine-Tuning with LoRA or QLoRA*: <https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md>
