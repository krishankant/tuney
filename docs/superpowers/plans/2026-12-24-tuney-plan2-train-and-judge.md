# tuney Part 2: train and judge (chapters 03–06)

**Goal:** train the small model, find out honestly whether it beats 52 of 98, and check what the training damaged.

## 1. Accept the final labels, as you asked
- Record the other 142 labels as "accepted, not individually checked", separate from the 8 you checked. Then unlock the final test set.
- Correct chapter 02, which now says a person checks all 150. Chapters 02 and 05 will say "8 of 150 checked by a person".

## 2. Chapter 03: how training works
- **Concept:** loss is how wrong the model is; training is many small steps that reduce it.
- **Demo:** a tiny model written by hand, which runs on any computer. A good learning rate, one that's too high, and training for so long that it memorises.

## 3. Chapter 04: LoRA and QLoRA
- **Concept:** freeze the big model and train a small add-on. A worked example by hand comes first.
- **Demo:** the first real run on the 102 examples in `train-v1`. The trial took 102 seconds.
- **Lab:** `tuney train` saves the settings, data version and result of every run. Run files must also show exactly which adapter was used.

## 4. Chapter 05: did it work?
- Score the `train-v1` model by type of message. In the trial it never said "urgent"; check whether that happens again.
- Write about 200 more examples, with more urgent messages and more cancellations that don't say "cancel". Grow the validation set from 12 to about 40.
- **Fair test of the cause:** compare (A) the 102 examples, (B) about 300 with the same share of urgent messages, and (C) about 300 with more urgent ones. If only C fixes it, balance was the cause. If B does too, it was simply more data.
- Give all three the same number of training steps, and train each three times with different random seeds.
- Make every choice on the dev set. Then use the final test set **once**, for the chosen model, the untuned small model and the 3B model with examples.

## 5. Chapter 06: what did it break?
- Ask about 40 questions outside the job: simple facts, following instructions, and requests it should refuse. Compare the model with and without the adapter.
- Use harmless training data only. Sources: arXiv 2405.09673, 2310.03693 and 2502.17424.

## 6. Check and finish
- Tests are written first, and every number shown comes from a saved run. One reviewer agent checks everything at the end, as last time.
- Commit on your Mac only, with tags `ch03` to `ch06`. Nothing goes to GitHub.

## Good to know
- **It may not beat the 3B model.** If so, the chapter says that. The result decides the text.
- **Training time:** nine runs in chapter 05, one at a time. At the trial's speed that's about 15 minutes, or more if they need more steps.
- **Your Mac:** 11 GB of disk is free and memory is tight, so closing heavy apps during training would help.
- **Label risk:** I wrote both the messages and the labels, so any mistake I repeat in both sets won't show up in the scores.

---

# Details fixed before any training run

**Spec:** `docs/superpowers/specs/2026-12-24-tuney-course-design.md` · **Execution:** in one session, one reviewer agent at the end.

## Interfaces
- `Status.accepted`; rows in `NAME.review.jsonl` may carry `"accepted": true` (label accepted without an individual check). `tuney data review SET --accept-rest`.
- `tuney/tiny/words.py` (chapter 03): a word-count classifier trained by hand in NumPy. `tuney/tiny/lora.py` (chapter 04): LoRA by hand.
- `tuney/train.py`: `tuney train NAME --data MIX --steps N --seed N`. Adapter in `adapters/NAME/` (not in git); record in `runs/train/NAME.json` (settings, data hash, losses, seconds, peak memory, adapter hash).
- Run-file headers gain `adapter_sha`. Older files without it stay valid for models with no adapter.
- `tuney/data/mixes.py`: `v1` (102), `v2-same` and `v2-urgent` (270 each).

## Chapter 05's experiment
| | Messages | Urgent | Per intent |
|---|---|---|---|
| A `v1` | 102 | 20 (20%) | 17 |
| B `v2-same` | 270 | 54 (20%) | 9 urgent + 36 normal |
| C `v2-urgent` | 270 | 108 (40%) | 18 urgent + 27 normal |

- B and C contain all of A, and have the same number of each intent. Only the urgent share differs.
- Same for all nine runs: 600 steps, seeds 0, 1, 2, batch 1, 8 layers, rank 8, learning rate 1e-4, the last step's adapter, the same 40 validation messages.
- **"Fixed"** means at least 18 of 23 urgent dev messages caught on average over three seeds, which is what the 3B model with examples catches.
- **Cause:** only C fixed → the urgent share. B and C both fixed → more data was enough. Neither → say so.
- **Choice:** the mix with the highest average "all three right" on dev, among those that are fixed; if none is, the highest average. Then the seed with the *middle* dev score, not the best one.
- **Final set, once:** the chosen adapter, the untuned small model without examples, and the 3B model with examples. No choice is made afterwards.

## Review focus
1. An interrupted training run must never look like a finished adapter.
2. A run file must refuse to continue with a different adapter that has the same name.
3. Loss that becomes NaN or infinite must be reported, not saved as a success.
4. "Accepted" labels must never be counted or described as checked by a person.
5. An odd reply (empty, not JSON, a list) must not crash any new score or probe.
