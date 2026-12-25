# 07 · Learning from a bigger model

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [06 What did it break?](06-what-did-it-break.md)** · **Next: [08 Compress, serve, roll back →](08-compress-serve-roll-back.md)**

---

Labelling is the slow, dull part of fine-tuning. So why not let a bigger model do it? In this chapter a 3B model labels our 270 training messages, and we measure two things: how often it's wrong, and how much that hurts the model trained on its labels.

The teacher's answers and all the test replies are saved, so the analysis runs on any computer.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Teacher** | A bigger model that writes the labels. | `llama3.2:3b` |
| **Student** | The small model trained on them. | our 0.6B model |
| **Distillation** | Training a student to copy a teacher. | this whole chapter |
| **Label noise** | Wrong labels in the training data. | “100 of 264 wrong” |
| **Systematic mistake** | The same mistake every time, not a random slip. | “broken means urgent” |

## 1. The idea in one sentence

**A student copies its teacher's mistakes too, so spend your checking time where the teacher is unsure, and never assume that sure means right.**

## 2. An analogy: the trainee and the old hand

A new clerk learns to sort the post by watching an experienced colleague. Most of what they pick up is right. But the colleague has always put anything marked “fragile” in the urgent tray, and nobody ever said that was wrong. Soon the trainee does it too.

**Where the analogy breaks:** a trainee may ask why. The student model sees only the finished labels. It has no way of telling a good rule from a bad habit.

## 3. The generic architecture

```mermaid
flowchart LR
    M[(Messages<br/>without labels)] --> A[Teacher:<br/>first way of asking]
    M --> B[Teacher:<br/>second way of asking]
    A --> C{Usable, and<br/>both agree?}
    B --> C
    C -->|yes| T[(Training data)]
    C -->|no| P[A person looks]
    P --> T
    T --> S[Train the student]
    S --> E[Test on labels the<br/>teacher never touched]
```

*In words:* ask the teacher twice, in two different ways. Where the answers agree, take the label. Where they don't, a person decides. Then test the student on messages labelled by someone other than the teacher. Otherwise you only measure how well it copies.

## 4. A real example

The idea is old by the standards of this field. In 2015 Hinton, Vinyals and Dean described training one small model to copy a whole group of models. They reported that "we can significantly improve the acoustic model of a heavily used commercial system by distilling the knowledge in an ensemble of models into a single model". An acoustic model is a part of speech recognition, and an ensemble is a group of models that vote.

Their student learnt from the teacher's probabilities (“70% this, 25% that”). Ours learns only from its final answers, which is simpler and works with any model you can send a prompt to. In 2023 Hsieh and others described the choice we face: small models are trained "by either finetuning with human labels or distilling using LLM-generated labels".

**Check the licence first.** Many models limit what you may do with their output. The Llama 3.2 licence allows training on it. But if the resulting model is "distributed or made available", its name must begin with “Llama”. We don't publish our trained models, so the rule doesn't affect us. It would affect you if you shipped one.

## 5. Tutorial

### Step 1: ask twice

```bash
uv run tuney teach --runs my-runs/teacher   # about 14 minutes, needs Ollama and llama3.2:3b
uv run tuney teach-report                   # works anywhere, from our saved answers
```

To see the report on your own teacher's answers, add `--runs my-runs/teacher`. To train on them, use `tuney train` with `--data teacher --teacher my-runs/teacher` and a new name.

The first time, the teacher gets the course's usual prompt with six examples. **That answer is its label.** The second time it gets the full labelling rules and no examples. That answer is only used to spot doubtful labels.

```python title="tuney/teach.py"
def doubt(e: Example, first: str, second: str) -> str | None:
    """Why this label deserves a look, without ever looking at the right answer."""
    a, b = read_label(e.message, first), read_label(e.message, second)
    if a is None:
        return "unusable answer"
    if a != b:
        return "the two answers differ"
    return None
```

Notice what this function doesn't have: our own label. In real life you wouldn't have one. That's the point.

### Step 2: how good is the teacher?

We do have our own labels, so we can mark its work. The six messages used as examples are left out, which leaves 264:

```text
teacher's labels on 264 messages (0 left out)
  intent    right: 219
  order_id  right: 261
  urgency   right: 204
  all three right: 164
  urgent labelled urgent: 86 of 105
  normal labelled urgent: 41 of 159
doubtful: 107, of which really wrong: 47
wrong but not doubted: 53
all three right after fixing the doubtful ones: 211
commonest mix-ups of intent:
   10 x order_status labelled product_question
    8 x cancel_order labelled return_request
    7 x return_request labelled product_question
    7 x damaged_item labelled product_question
    4 x cancel_order labelled order_status
    3 x return_request labelled order_status
```

**The teacher gets 164 of 264 completely right, or 62%.** Order numbers are nearly perfect. Urgency is the weak point: it calls 41 of 159 ordinary messages urgent.

**Asking twice finds about half the mistakes.** It flags 107 labels, and 47 of those are wrong. But 53 wrong labels aren't flagged, because the teacher gave the same wrong answer both times. Here are some:

| Message | Ours | Teacher, both times |
| --- | --- | --- |
| “The mat's valve is broken so it won't blow up.” | normal | high |
| “box for 4238 was crushed and the pan is dented” | normal | high |
| “I bought gloves, you posted mittens.” | normal | high |
| “We sail in the morning. How do I re-arm the lifejacket from 8824?” | high | normal |

See the pattern? To this teacher, a broken or wrong item is urgent, and a question isn't, even with a deadline in it. It holds this view consistently, so asking again doesn't help. **Disagreement finds the places where a model wavers. It can't find the places where it's confidently wrong.** To catch those, a person has to read a sample of the labels that weren't flagged.

### Step 3: train on each kind of label

A fair test changes only the labels. All three groups use the same 270 messages in the same order, with the same settings:

| | Labels | Right, of 270 | Labels a person looks at |
| --- | --- | --- | --- |
| **Ours** | written for this course | 270, by definition | 270 |
| **Teacher** | the teacher's, unchecked | 170 | 0 |
| **Teacher, fixed** | the teacher's, with the doubtful ones replaced by ours | 217 | 109 |

Each is trained three times, with three seeds. The three models trained on our labels are the ones from chapter 05.

```bash
bash examples/ch07/six_runs.sh      # about 30 minutes, Apple Silicon only
```

### Step 4: a fresh test

Chapter 05 used up the final test set, so we wrote a new one: 100 messages, 35 of them urgent. In 20 of those, danger is the only clue, because that's where chapter 05 found the model weakest. The labels were fixed and committed before any of the six new models was trained. No person has checked them.

```bash
bash examples/ch07/fresh_test.sh
uv run python examples/ch07/compare_labels.py
```

```text
average of three seeds (lowest-highest)
                      all three          intent   urgent caught   danger caught    false alarms
out of                      100             100              35              20              65
our labels         67.7 (65-72)    81.0 (79-82)    21.3 (20-24)       6.7 (5-9)       3.7 (3-5)
teacher            52.0 (44-59)    72.7 (68-77)    20.3 (18-25)      9.3 (7-12)     10.7 (6-20)
teacher, fixed     67.3 (64-72)    84.0 (80-91)    24.3 (20-32)     11.3 (7-17)      7.0 (3-12)

message by message, right in at least two of three seeds
  our labels against teacher: all three 22 to 9 (p = 0.0294), urgent caught 8 to 6 (p = 0.7905)
  our labels against teacher, fixed: all three 13 to 18 (p = 0.4731), urgent caught 4 to 8 (p = 0.3877)
  teacher, fixed against teacher: all three 20 to 2 (p = 0.0001), urgent caught 6 to 0 (p = 0.0312)
```

**Unchecked teacher labels cost a lot.** The student drops from about 68 to 52 right. Message by message that's 22 to 9 (p = 0.029), and the dev set says the same (21 to 5).

**Fixing the doubtful labels wins most of it back.** That student scores 67, against 52 without the fixes: 20 to 2.

**Is it as good as using our own labels?** On this test we can't tell them apart (p = 0.47). But look at the dev set before you celebrate:

```bash
uv run python examples/ch07/compare_labels.py dev
```

```text
average of three seeds (lowest-highest)
                      all three          intent   urgent caught                    false alarms
out of                       98              98              23                              75
our labels         78.3 (78-79)    85.3 (83-87)    21.7 (21-22)                       4.3 (3-7)
teacher            60.3 (49-66)    77.3 (74-81)    19.0 (17-21)                     15.0 (8-27)
teacher, fixed     66.7 (53-74)    83.3 (77-87)    20.7 (19-23)                     13.7 (7-26)

message by message, right in at least two of three seeds
  our labels against teacher: all three 21 to 5 (p = 0.0025), urgent caught 3 to 1 (p = 0.6250)
  our labels against teacher, fixed: all three 17 to 9 (p = 0.1686), urgent caught 2 to 1 (p = 1.0000)
  teacher, fixed against teacher: all three 16 to 8 (p = 0.1516), urgent caught 2 to 1 (p = 1.0000)
```

There, our labels lead by 78 to 67. That isn't a clear difference either (p = 0.17), but it points the other way. And one of the three “fixed” models got only 53 of 98, while the three trained on our labels got 78, 78 and 79. So the honest summary is: **reviewing 109 labels instead of 270 got us close, perhaps with less steady results.** Two tests of about 100 messages can't settle more than that.

### Two surprises

**The student may even pass its teacher.** With examples in its prompt, the 3B teacher gets 58 of 100 on the fresh test. The three students trained on its repaired labels get 64, 72 and 66. Only the 72 is clearly better by our test (p = 0.034, against 0.33 and 0.29 for the others). And they had help: 109 of their labels are ours.

**Wrong labels hurt less than you'd expect.** In the repaired set, 53 of 270 labels are still wrong, about one in five, and the student still does well. A likely reason, which we didn't test, is that a small model can't memorise every odd label in a few passes, so it learns the common pattern. That helps with random slips. It doesn't help with systematic mistakes, because there the mistake *is* the common pattern: on the fresh test the unchecked student raises 10.7 false alarms, against 3.7 for ours.

### How far to trust this

- **Our labels have a home advantage.** The same AI model wrote our training labels and the test labels. If it has a bad habit, it's in both, and it won't show.
- **“A person looks” was simulated.** We put our own label back wherever the check raised a doubt. A real reviewer makes mistakes too.
- **Teachers differ.** We planned to use a 4B model, but it was too slow on our 8 GB laptop. A stronger teacher would make fewer mistakes, and perhaps different ones.

## Self-check

1. You ask a teacher the same question twice and get the same label. What does that tell you?
2. Your student agrees with its teacher on 97% of the test messages. Is it good at the job?
3. You have time to check 100 of 1,000 teacher labels. Which ones?

<details><summary>Answers</summary>

1. That the teacher is consistent, not that it's right. Of the labels our check didn't flag, about a third were wrong.
2. You can't tell. It's good at copying. You need a test set the teacher didn't label.
3. Mostly the doubtful ones, but keep some, say 20 or 30, for a random sample of the rest. That's the only way to see systematic mistakes.

</details>

## Key terms

**Teacher** · **student** · **distillation** · **label noise** · **systematic mistake**

## Sources

- Hinton, Vinyals and Dean, *Distilling the Knowledge in a Neural Network* (2015): <https://arxiv.org/abs/1503.02531>
- Hsieh and others, *Distilling Step-by-Step!* (2023): <https://arxiv.org/abs/2305.02301>
- Llama 3.2 Community License: <https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama3_2/LICENSE>
