# tuney Part 3: make it useful (chapters 07–09 and the website)

**Goal:** test whether a bigger model can do the labelling, run the tuned model as a small service that can be rolled back, decide honestly whether it's worth keeping, and publish the course as a website.

## 1. A fresh test set
- Chapter 05 used up the final test set, so new claims need new messages: 100 of them, about 35 urgent, 20 of those with danger as the only clue.
- I write and label them before any new training, and seal them like the first set. The course will say no person has checked them, unless you want to.

## 2. Chapter 07: learning from a bigger model
- **Concept:** a bigger "teacher" model labels the data, and a small "student" learns from it. This is called distillation.
- **Change from the design:** the teacher is `llama3.2:3b`, not `qwen3.5:4b`. I tried both. The 4B model gave no answer in almost two minutes; the 3B takes about 0.7 seconds a message, and got 5 of 8 test messages right (counting the text "null" as "no order number").
- **Demo:** the teacher labels the 270 training messages we already have. We compare its labels with ours and see which kinds it gets wrong.
- **Fair test:** same messages, same order, same settings. Only the labels differ:
  - (A) our labels: the three models from chapter 05, already trained;
  - (B) the teacher's labels, unchecked;
  - (C) the teacher's labels, with only the suspicious ones corrected. Code picks those without seeing our labels, for example where the teacher disagrees with itself when asked in a different way.
- Train B and C three times each. Report how many labels had to be reviewed for C, and score all three on the fresh test set once.

## 3. Chapter 08: compress, serve, roll back
- **Compress:** the same adapter on the 4-bit and full-precision model, and merged in against kept separate. Compare score, speed, memory and size on disk.
- **Serve:** a small local service that takes a message and returns a checked record. If the model's reply is unusable, it says so instead of guessing.
- **Roll back:** a list of versions with one marked "live". We put chapter 04's model live (the one that never says "urgent"), let a check catch it, and go back to the good version with one command.

## 4. Chapter 09: was it worth it?
- One page comparing every option: quality, danger messages missed, speed, memory and upkeep, ending in **keep or drop**. The evidence decides.
- Measure one cheap safety net: a simple word check for danger beside the tuned model, including its false alarms. The word list is written before the fresh test set is scored.
- Cover other tools (Hugging Face PEFT, Unsloth, cloud tuning) and preference training in brief, from their own docs.
- Include a real, public company example with a checked source. If I can't find a good one, the chapter says so.

## 5. The website
- The same setup as your shippy course: search, light and dark mode, diagrams, and automatic publishing from GitHub.
- Check every page, link and diagram on desktop and phone sizes before it goes live.

## 6. Check and finish
- Tests come first. Every command a reader is told to run is also tried from a fresh copy; missing that is how chapter 04's script got published broken.
- One reviewer agent at the end, then one round of fixes.
- Commit on your Mac with tags `ch07` to `ch09`. **I'll ask before pushing or turning the website on.**

## Good to know
- **Training time:** six new runs, about 25 minutes in total, one at a time.
- **Download:** the full-precision model, about 1.2 GB. You have 9.5 GB free.
- **It may show no clear difference.** With 100 messages, only a fairly large gap between A, B and C can be seen. If so, the chapter says "can't tell".
- **Danger stays unsolved in the model.** I'm not retraining for it here, to keep chapter 07 a test of labels only. Chapter 09 counts it against the model.
- **Licence:** Llama 3.2 has a naming rule for published models trained on its output. We won't publish the trained models, and the chapter explains the rule.

---

**Spec:** `docs/superpowers/specs/2026-12-24-tuney-course-design.md` · approved by the user on 2026-12-24, built in one session with one reviewer at the end.

## Details fixed before any new training or scoring

**Fresh test set** (`data/final2.jsonl`, 100 messages): damaged 22, product 18, the other four 15 each. 35 urgent: 20 where danger is the only clue, 15 with a day or time. Ids of the 20 are listed in `data/final2-danger.txt`. Sealed like `final`; all labels recorded as accepted, not checked.

**Danger word check** (`tuney/danger.py`): written from the labelling rules and the training messages, and committed before `final2` exists. Not changed afterwards.

**Teacher** (`llama3.2:3b`) is asked twice about each of the 270 `v2-urgent` messages:
1. with the course's prompt and six examples; this answer is its label;
2. with the full labelling rules and no examples; this answer is only used to find doubtful labels.

Code may tidy the word "null" into a real null. A label is **doubtful** if the first answer is unusable (unknown value, or an order number that isn't in the message) or if the two answers differ in any field. The check never sees our labels.
- Arm A: our labels = `ch05-v2-urgent-s0..2`, already trained.
- Arm B (`teacher`): the first answer, or the second if the first is unusable. If both are unusable the message is left out, and the chapter says how many.
- Arm C (`teacher-fixed`): B, with every doubtful label replaced by ours.
- All: 600 steps, seeds 0, 1, 2, the same 40 validation messages, so the order is the same.
- The six example messages are among the 270, so the teacher's accuracy is counted on the other 264.

**Judging chapter 07:** all nine models on `final2`, once. Compare all-three-right with the majority of three seeds, paired. p < 0.05 is a difference; otherwise "can't tell". Urgent and danger messages are reported beside it.

**Compression** (chapter 08): the chosen adapter `ch05-v2-urgent-s1` on `dev`: 4-bit and bf16, each separate and merged.

**Canaries** (`data/canaries.jsonl`): 10 plain messages, 4 urgent. The check passes with at least 8 of 10 fully right and at least 3 of 4 urgent caught.

**Capstone:** options scored on `final2`: small model untuned, 3B with examples, chosen tuned model, and tuned model plus word check.

## Review focus
- A sealed set can't be scored, or used for training or validation, without `--final`.
- The service never returns a record it can't stand behind: unknown values, an order number not in the message, cut-off or empty replies, wrong JSON types, non-UTF-8 bodies.
- Going live with a missing or changed adapter is refused, and the version already serving keeps serving. Rolling back works after a restart, and with nothing to go back to it says so.
- Teacher labels that are unusable never reach training silently.
- Every documented command starts from a fresh copy with the committed files in place.

## Tasks
1. Word check, fresh test set, seal. 2. Teacher labelling, six runs, chapter 07. 3. Merge, service, versions, chapter 08. 4. Capstone, chapter 09. 5. Website. 6. Fresh-copy check, review, one fix pass.
