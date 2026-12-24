# tuney: course design

**Date:** 2026-12-24 · **Status:** approved by the user (2026-12-24)

## Intent and the why

tuney teaches **fine-tuning small language models**. The other courses in the series build around a model: its tools, documents, tests, defences, gateway and teammates. None of them changes the model itself. tuney does, and asks whether it was worth doing.

**The question the course answers:** can a tiny model, trained on our own examples, do one narrow job as well as a larger one, and is it worth the upkeep?

**Who it's for:** Python developers who have called an LLM API. No machine-learning background is needed. Every term is explained where it first appears.

**The story:** Kestrel Outfitters, the invented outdoor shop from the earlier courses, gets a stream of support messages. Each has to become a small record that software can route:

> "Order 1042 came torn, I leave Friday" → `{"intent": "damaged_item", "order_id": "1042", "urgency": "high"}`

The reader starts with a prompt, finds where it fails, trains a 0.6B model to do the job, and then finds out what the training got wrong.

## Goals

A reader who finishes can:
- choose between a prompt, RAG and fine-tuning, and say why;
- build a test set and a baseline before training anything;
- write, clean, balance and split training data;
- explain loss, learning rate, overfitting, LoRA and QLoRA in plain words, with a worked example of each;
- train an adapter on a laptop, and judge it by each kind of message, not only one overall score;
- check what the training damaged;
- use a larger model to label data, and check those labels;
- serve, version and roll back a tuned model;
- decide whether to keep it.

Every chapter teaches on its own page. External links are citations only.

## Non-goals

- Training a model from scratch, or tuning large models.
- Reinforcement learning (RLHF, DPO, GRPO). Chapter 09 explains in one paragraph what they are for.
- A tour of fine-tuning tools. Others are compared from their docs in chapter 09.
- Teaching the model facts. Chapter 00 explains why RAG suits facts better.

## Anti-goals (it fails even if it works)

- Fine-tuning presented as the answer. A well-prompted larger model is always in the comparison, and may win.
- A headline score that hides a failure. In our trial, the tuned model looked best while missing every urgent message.
- A weak baseline that makes tuning look good. Every setup gets the same instructions, a fair answer-length limit, and has its raw replies read.
- Invented numbers or incidents. Anything not measured is marked *illustrative*.
- Harmful training data. Chapter 06 measures refusals with harmless training data only.

## What the trial showed (`trial/`)

| Setup | Fully correct (of 48) | Urgent caught (of 11) |
|---|---|---|
| 0.6B, plain prompt | 8 | 8 |
| 0.6B, examples in prompt | 8 | 8 |
| **0.6B, tuned on 102 examples** | **29** | **0** |
| llama3.2:3b, plain prompt | 19 | 10 |
| llama3.2:3b, examples in prompt | 25 | 10 |

What this settles, and what it doesn't:
- Training fits on the 8 GB Mac: 102 seconds, with a 5.5 MB adapter.
- Tuning clearly helped the small model. It did not clearly beat the prompted 3B model (exact p = 0.54).
- "Always normal" urgency is the course's main teaching case. Only 20 of the 102 training examples were urgent. That is a likely cause, not a proven one; chapter 05 tests it.
- Cancellations were often labelled as returns, which is a second real error to study.

## Constraints (checked 2026-12-24)

| Thing | State | Consequence |
|---|---|---|
| Mac | M2, 8 GB memory, about 12 GB free disk, swap nearly full | Nothing larger than 1B is trained. Only one model runs at a time. |
| `mlx-lm` | 0.32.2 trains, serves and merges adapters | Pinned to this version. |
| Student model | `mlx-community/Qwen3-0.6B-4bit`, 351 MB, Apache 2.0 | Used throughout. |
| Teacher model | `qwen3.5:4b` in Ollama is Apache 2.0. Llama 3.2's licence adds a naming rule for models improved with it. | Use qwen3.5:4b for labelling. Not yet tried on this task. |
| Ollama export | MLX's own GGUF export covers Mistral, Mixtral and Llama-style models, not Qwen | Serve with `mlx_lm.server`. Ollama is described, not required. |
| Readers without an Apple Silicon Mac | The training labs target Apple Silicon | Saved replies and scores ship with the course, so everyone can do the scoring and analysis. |

## Approaches considered

| | Approach | Trade-off | Verdict |
|---|---|---|---|
| A | `mlx-lm` for real training, plus tiny hand-written versions of training and LoRA | Runs on this Mac, and the reader sees inside. Training is Apple-only. | **In the approved plan, and proven by the trial** |
| B | PyTorch with Hugging Face PEFT | The most widely used tools. Heavier to install, and untested on this 8 GB Mac. | Compared in chapter 09 |
| C | A cloud GPU notebook | Works for everyone and allows bigger models. Needs an account and an internet connection. | Fallback only |

## Data

| Set | Size | Used for |
|---|---|---|
| Train v1 | the trial's 102 | The first training run, kept with its flaw |
| Train v2 | about 300, with more urgent messages and cancellations | The fix |
| Development | the trial's 48 test messages plus about 50 new | Reading errors and choosing settings |
| **Final test** | about 150 new, at least 45 of them urgent | Scored only when a chapter reports a final result |

- The final test set is written before train v2 and its messages are never used to choose settings.
- **The user checks the labels** of the final test set. The rule for "urgent" is written down first, because that is where people will disagree.
- A script blocks exact and near-duplicate messages across sets.
- About 150 messages gives roughly ±8 percentage points on the overall score, and 45 urgent ones roughly ±15 on urgent messages caught. When a comparison can't separate two setups, the chapter says "can't tell".

## Format (same as the series)

Each chapter follows the same sequence: words you'll meet; the idea in one sentence; an everyday analogy and where it breaks down; a diagram with an "In words:" caption; a real, sourced example; the tutorial with real output; self-check, key terms and sources. Anything numeric is worked through step by step.

## The lab: `tuney`

- `tuney/data/`: loading, checking, balancing and splitting messages.
- `tuney/models/`: one interface to three backends: MLX, Ollama and a scripted fake for tests.
- `tuney/grade/`: field scores, urgent messages caught, confusion table, uncertainty, and paired comparison.
- `tuney/tiny/`: training and LoRA written by hand in NumPy, small enough to read in one sitting.
- `tuney/train/`: runs `mlx-lm` from a config file, and records the data version, settings and result.
- `tuney/registry/`: which adapter is live, and rolling back.
- `runs/`: saved replies and scores, committed so results can be checked without a model. Adapters stay out of git, except the one readers need.

## Chapters

### Part 1: before you train

| # | Chapter | The lab gains | The tutorial proves |
|---|---|---|---|
| 00 | Prompt, RAG or fine-tune? | — | Three Kestrel problems, each needing a different answer, and when not to tune. |
| 01 | Baseline first | Test sets, grader, model interface | Prompted 0.6B and 3B models are scored, and their raw replies read. A too-short answer limit ruins a baseline, as it did in the trial. |
| 02 | Training data | Checks, balance report, splits | A duplicate that leaks into the test set raises the score without improving the model. |

### Part 2: train and judge

| # | Chapter | The lab gains | The tutorial proves |
|---|---|---|---|
| 03 | How training works | A tiny model trained by hand | Loss falls step by step. Too high a learning rate breaks it, and too many steps memorise. |
| 04 | LoRA and QLoRA | LoRA by hand, then the first real run | The adapter trains about 0.24% of the parameters, and the model starts out unchanged. |
| 05 | Did it work? | Per-class scores, uncertainty, paired comparison | **The best overall score misses every urgent message.** Balance the data, retrain, and check on the final test set whether that was the cause. |
| 06 | What did it break? | A small probe set of other skills and refusals | How the tuned model behaves outside its job, and the same check with the adapter removed. |

### Part 3: make it useful

| # | Chapter | The lab gains | The tutorial proves |
|---|---|---|---|
| 07 | Learning from a bigger model | Teacher labelling with a review step | How often the teacher is wrong, and whether its labels train as good a model as checked labels. |
| 08 | Compress, serve, roll back | Local API, adapter registry | Merged against separate adapter, 4-bit against full precision, and a bad version rolled back. |
| 09 | Capstone: was it worth it? | A one-page decision report | Quality, speed, memory and upkeep for every option, ending in keep or drop. |

If balancing the data doesn't fix urgency, chapter 05 says so and shows what was tried. The result decides the text, not the reverse.

### Sources (links checked 2026-12-24; quotes verified when written)

- LoRA (arXiv 2106.09685) and QLoRA (2305.14314): ch04
- LIMA, on a small set of carefully chosen examples (2305.11206): ch02
- Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations? (2405.05904): ch00
- LoRA Learns Less and Forgets Less (2405.09673): ch06
- Fine-tuning Aligned Language Models Compromises Safety (2310.03693) and Emergent Misalignment (2502.17424): ch06
- Distilling the Knowledge in a Neural Network (1503.02531) and Distilling Step-by-Step (2305.02301): ch07
- `mlx-lm` LoRA and server docs: ch04, ch08

A public real-world case for chapter 09 is still to be found.

## Verification

- Lab code is written test-first. Tests use the fake model and need no download.
- Training runs are repeated with three random seeds before a chapter claims an improvement.
- Every comparison shows each class beside an "always give the same answer" baseline.
- Chapter code must match the source, every link must load, and every quote must appear in its source.
- Live runs happen one model at a time, and are kept short.

## Build order

1. Chapters 00-02, with the final test set. **Pause for the user to check the labels.**
2. Chapters 03-06.
3. Chapters 07-09 and the site.

Each step gets its own implementation plan.

## Decided by the user

- The subject, and the name and home: `tuney`, in `~/claudecode/tuney`.
- The plan of 24 December: the task, the 0.6B model, `mlx-lm`, and chapters 00-09.

## Claude's calls (can be changed)

- The trial's test messages become development data, because their errors have been studied.
- A new final test set of about 150 messages.
- The urgency failure is kept as chapter 05's main lesson.
- Three seeds for each claimed improvement.
- Nothing is published to GitHub until the user asks.
