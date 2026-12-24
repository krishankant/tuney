# 05 · Did it work?

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [04 LoRA and QLoRA](04-lora-and-qlora.md)** · **Next: [06 What did it break? →](06-what-did-it-break.md)**

---

Chapter 04 ended with a tuned model that gets 50 of 98 messages completely right, almost level with a model five times its size. This chapter finds out what that number hides, tests the obvious explanation, and discovers that **our explanation was only part of the story**. Then it uses the sealed final test set, once.

Every number here comes from saved replies, so you can check them on any computer. If you train the models yourself, put `RUNS=my-runs` in front of the Python scripts to use your own replies.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Subgroup** | One kind of message, scored separately. | `--by-intent` |
| **Hypothesis** | An explanation you can test, and that could turn out false. | “too few urgent examples” |
| **Control** | A comparison where only one thing changes. | `v2-same` against `v2-urgent` |
| **Seed** | The starting point for the random choices, such as the order of the examples. | `s0`, `s1`, `s2` |
| **Pass** | Seeing every training example once. Also called an epoch. | 600 steps ÷ 102 examples |
| **Final test** | Messages kept sealed until every choice has been made. | `--final` |

## 1. The idea in one sentence

**Before believing a score, look at the parts it's made of, repeat the run, and change one thing at a time.**

## 2. An analogy: the smoke alarm that never goes off

You buy a smoke alarm and test it for a year. It was right on 364 days out of 365: no alarm, no fire. On one day there was a fire, and it stayed silent. It scored 99.7%, and it's useless.

**Where the analogy breaks:** with an alarm you'd notice at once, since fires are what it's for. In a table of model scores, the row that matters most looks like all the others. You have to decide which one it is before you look.

## 3. The generic architecture

```mermaid
flowchart TD
    S[One good overall score] --> P[Split it by kind of message]
    P --> Q{Does any part fail?}
    Q -->|yes| H[Write down a possible cause]
    H --> C[Change only that,<br/>with several seeds]
    C --> R{Did it behave<br/>as predicted?}
    R -->|no| H
    R -->|yes| D
    Q -->|no| D[Choose by a rule<br/>written down earlier]
    D --> F[Final test, once]
```

*In words:* take the score apart. If a part fails, guess why, and test the guess by changing only that. If the test disagrees with you, believe the test. Choose a model by a rule you wrote before seeing results, and only then open the final test set.

## 4. Two real examples

**An average can hide who it fails.** In 2018 researchers tested three commercial programs that guess a person's gender from a photo. The error rate was "never worse than 0.8 percent" for light-skinned men. For darker-skinned women it was above 20 percent in one program and above 34 percent in the other two. MIT's report also mentions a company claiming more than 97% accuracy for a face-recognition system. The test photos behind that figure were "more than 77 percent male and more than 83 percent white".

**A single run can fool you.** In 2020 Dodge and others fine-tuned the same model hundreds of times, changing only the seed. They found that "even with the same hyperparameter values, distinct random seeds can lead to substantially different results". (Hyperparameters are your settings, such as the learning rate.) One of the two things they traced it to was the order of the training examples.

Both of these are about to happen to us.

## 5. Tutorial

### Step 1: take the score apart

```bash
uv run tuney score --by-intent runs/ch04-v1.jsonl
```

```text
set: dev
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer        4/98     2%-10%      17      42      75    0/23      0    0       
ch04-v1                      50/98    41%-61%      67      93      75    0/23      0    0   0.26
  order_status                5/16    14%-56%       5      15      12     0/4      0    0       
  return_request             11/16    44%-86%      16      14      13     0/3      0    0       
  damaged_item                8/17    26%-69%      13      17      11     0/6      0    0       
  wrong_item                 11/16    44%-86%      15      16      12     0/4      0    0       
  product_question           11/16    44%-86%      13      15      14     0/2      0    0       
  cancel_order                4/17    10%-47%       5      16      13     0/4      0    0       
```

**It caught 0 of 23 urgent messages.** It wrote `normal` for all 98. Its urgency score is 75, exactly what you'd get by always answering “normal”. A customer whose gas canister is hissing would wait in the same queue as one asking about sock sizes.

There are other weak spots. Only 5 of 17 cancellations are recognised, and most of the rest are called returns. Only 5 of 16 questions about orders are recognised too.

### Step 2: a guess, and a fair test

The obvious guess is that only 20 of the 102 training messages are urgent, so “normal” is a safe bet. **More urgent examples should fix it.** We believed this when we planned the course.

We could add urgent messages, retrain, and see. But then two things change together: there'd be more urgent messages *and* more messages. So we made three training mixes:

| Mix | Messages | Urgent | What it tests |
| --- | --- | --- | --- |
| `v1` | 102 | 20 (20%) | the original |
| `v2-same` | 270 | 54 (20%) | more data, same share |
| `v2-urgent` | 270 | 108 (40%) | more data, and more of it urgent |

Both larger mixes contain all of `v1`, and have 45 messages of each intent. If only `v2-urgent` works, the share was the cause. If both do, more data was enough.

Before training anything, we wrote these rules down:
- Each mix is trained **three times**, with seeds 0, 1 and 2, for 600 steps each.
- “Fixed” means catching at least **18 of 23** urgent messages on average. That's what the 3B model with examples catches.
- Among the fixed mixes, take the one with the highest average score. Then take its **middle** seed. The best seed would be the luckiest one, and luck won't repeat on new messages.

The code also needs a rule for ties: it takes the lower seed number. We hadn't written that one down beforehand.

```python title="tuney/grade/seeds.py"
def middle_seed(scores: list[Score]) -> int:
    """The seed with the middle score. Taking the best one would be taking the luckiest one."""
    order = sorted(range(len(scores)), key=lambda i: (scores[i].all_three, i))
    middle = scores[order[len(order) // 2]].all_three
    return min(i for i, s in enumerate(scores) if s.all_three == middle)
```

### Step 3: the guess doesn't hold up

```bash
bash examples/ch05/nine_runs.sh            # about 45 minutes, Apple Silicon only; replies go to my-runs/
uv run python examples/ch05/compare_mixes.py
```

```text
average of three seeds (lowest-highest)
                 all three   urgent caught    false alarms   cancellations
out of                  98              23              75              17
v1            69.0 (65-72)    20.3 (18-23)      7.3 (2-16)     11.3 (9-14)
v2-same       77.7 (71-82)    20.3 (19-21)       2.0 (1-3)    15.3 (15-16)
v2-urgent     78.3 (78-79)    21.7 (21-22)       4.3 (3-7)    15.0 (14-16)

message by message, right in at least two of three seeds
  v1 against v2-same: all three 3 to 15 (p = 0.0075), urgent caught 0 to 1 (p = 1.0000)
  v2-same against v2-urgent: all three 7 to 5 (p = 0.7744), urgent caught 0 to 1 (p = 1.0000)
  v1 against v2-urgent: all three 3 to 13 (p = 0.0213), urgent caught 0 to 2 (p = 0.5000)

urgency fixed (18 or more caught on average): v1 yes, v2-same yes, v2-urgent yes
our rule picks: v2-urgent, seed 1
```

**All three are fixed, including the original 102 messages.** So at this length, neither a higher share of urgent messages nor more data was needed. With the same examples as chapter 04, the model now catches 18 to 23 of the 23.

So what changed? Chapter 04 trained for 300 steps. These runs took 600.

### Step 4: change only the length

This step wasn't in our plan. We added it after seeing the result, which makes it an exploration and not a planned test.

With the same seed, a run that stops at 300 steps is exactly the first half of the 600-step run. We checked: all the losses match. So we trained all nine again and stopped halfway:

```bash
bash examples/ch05/half_as_long.sh         # about 25 minutes
uv run tuney score runs/ch05-*-300-*.jsonl
```

```text
set: dev
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer        4/98     2%-10%      17      42      75    0/23      0    0       
ch05-v1-300-s0               74/98    66%-83%      85      93      89   16/23      2    0   0.29
ch05-v1-300-s1               46/98    37%-57%      71      78      79    5/23      1    0   0.27
ch05-v1-300-s2               71/98    63%-80%      80      96      91   20/23      4    0   0.28
ch05-v2-same-300-s0          54/98    45%-65%      71      96      75    0/23      0    0   0.30
ch05-v2-same-300-s1          62/98    53%-72%      78      95      80    5/23      0    0   0.27
ch05-v2-same-300-s2          62/98    53%-72%      74      98      84   10/23      1    0   0.31
ch05-v2-urgent-300-s0        72/98    64%-81%      83      91      93   19/23      1    0   0.26
ch05-v2-urgent-300-s1        60/98    51%-70%      65      90      94   20/23      1    0   0.27
ch05-v2-urgent-300-s2        69/98    61%-79%      78      95      92   21/23      4    0   0.40
```

Read the `urgent caught` column from top to bottom.

**A single short run is a lottery.** The same 102 messages caught 16, 5 or 20, depending on the seed. The chapter 04 run caught 0, and it had the same data, steps *and* seed as the first row here. The only difference was that it used 12 validation messages instead of 40. The model never trains on those. But shuffling them uses up random numbers, which changed the order of the training messages from the second pass on. You can see it in the training records: the two runs have identical training losses at steps 50 and 100, and part ways by step 150. If we'd happened to get the first row in chapter 04, we might never have noticed a problem.

**Now the mix matters.** Here are the averages:

```bash
uv run python examples/ch05/compare_mixes.py 300
```

```text
average of three seeds (lowest-highest)
                 all three   urgent caught    false alarms   cancellations
out of                  98              23              75              17
v1            63.7 (46-74)     13.7 (5-20)       2.3 (1-4)     10.0 (5-14)
v2-same       59.3 (54-62)      5.0 (0-10)       0.3 (0-1)      9.3 (5-17)
v2-urgent     67.0 (60-72)    20.0 (19-21)       2.0 (1-4)    13.7 (12-16)

message by message, right in at least two of three seeds
  v1 against v2-same: all three 17 to 6 (p = 0.0347), urgent caught 13 to 1 (p = 0.0018)
  v2-same against v2-urgent: all three 12 to 23 (p = 0.0895), urgent caught 0 to 16 (p < 0.0001)
  v1 against v2-urgent: all three 13 to 13 (p = 1.0000), urgent caught 0 to 4 (p = 0.1250)
```

At 300 steps, `v2-same` catches 5 on average and `v2-urgent` catches 20. Compared message by message, that's 0 to 16. So our guess wasn't foolish. It was incomplete: the share matters a lot when training is short.

And look at `v2-same` against `v1`. **More data with the same share did worse** on urgent messages, 1 to 13. In 300 steps the model saw each of the 270 messages about once, and each of the 102 about three times.

### What we think is going on

In chapter 03, the tiny model's loss almost halved before it caught a single urgent message. It learnt “most messages are normal” first, because that's the easiest thing to learn. The same pattern fits here:

- **Stop too early** and you may catch the model while it still answers “normal” to everything. Whether you do depends on luck.
- **More urgent examples** get it past that point sooner, and more reliably.
- **More training** gets it past that point with any of our three mixes.

| | 300 steps | 600 steps |
| --- | --- | --- |
| `v1` | 2.9 passes, 13.7 caught | 5.9 passes, 20.3 caught |
| `v2-same` | 1.1 passes, 5.0 caught | 2.2 passes, 20.3 caught |
| `v2-urgent` | 1.1 passes, 20.0 caught | 2.2 passes, 21.7 caught |

We tested the effect of the mix and the length directly. The explanation of *why* is our reading of it, and not something these runs prove.

**What more data did buy** is the overall score: about 78 of 98 instead of 69. It helped with cancellations too: about 15 of 17 recognised instead of 11. The two larger mixes can't be told apart (p = 0.77).

### Step 5: open the final test, once

Our rule picks `v2-urgent`, seed 1, with 78 of 98. It was close: the two larger mixes average 78.3 and 77.7, and seeds 1 and 2 are tied. It did not pick `v2-same` seed 2, which got the highest score of all, 82.

Now for the 150 sealed messages:

```bash
bash examples/ch05/final.sh
uv run tuney score runs/ch05-final-*.jsonl
```

```text
set: final
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer      14/150     6%-15%      25      60     103    0/47      0    0       
ch05-final-big-few          85/150    49%-64%     108     147     123   42/47     22    0   1.15
ch05-final-small-zero       29/150    14%-26%      59      89      78   33/47     45   22   0.81
ch05-final-tuned           105/150    62%-77%     118     148     132   42/47     13    0   0.40
```

```bash
uv run tuney compare runs/ch05-final-tuned.jsonl runs/ch05-final-big-few.jsonl
```

```text
only ch05-final-tuned right: 40
only ch05-final-big-few right: 20
p = 0.0135
ch05-final-tuned is better on these messages
```

**The tuned 0.6B model beats the 3B model with examples: 105 to 85.** They catch the same number of urgent messages, 42 of 47, and the tuned model raises fewer false alarms. The untuned small model got 29.

**It also did worse than on the dev set:** 70% instead of 80%. That's a common pattern, and the reason to have a final set. We had read the dev mistakes before writing the new training messages, and chose our model using dev scores. The 70% is the number to quote.

How far to trust it:
- The range is 62% to 77%. That covers luck in which messages are in the test, not luck in training. We tested one adapter on the final set, not three.
- The same AI model wrote the training messages and the test messages, and could see the test messages while writing the larger mixes. Real customers will write in ways neither set covers.
- A person checked 8 of the 150 labels. The other 142 were accepted unchecked.

### Step 6: take the final score apart too

We learnt in step 1 not to stop at the total, so:

```bash
uv run tuney score --by-intent runs/ch05-final-tuned.jsonl runs/ch05-final-big-few.jsonl
```

```text
set: final
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer      14/150     6%-15%      25      60     103    0/47      0    0       
ch05-final-tuned           105/150    62%-77%     118     148     132   42/47     13    0   0.40
  order_status               16/25    45%-80%      19      25      21     9/9      4    0       
  return_request             19/25    57%-89%      19      25      24     7/7      1    0       
  damaged_item               15/25    41%-77%      21      25      18    6/10      3    0       
  wrong_item                 21/25    65%-94%      22      24      25     7/7      0    0       
  product_question           16/25    45%-80%      17      24      22     5/6      2    0       
  cancel_order               18/25    52%-86%      20      25      22     8/8      3    0       
ch05-final-big-few          85/150    49%-64%     108     147     123   42/47     22    0   1.15
  order_status               10/25    23%-59%      16      23      19     7/9      4    0       
  return_request             19/25    57%-89%      20      25      24     7/7      1    0       
  damaged_item               11/25    27%-63%      15      25      20   10/10      5    0       
  wrong_item                 13/25    33%-70%      19      25      19     7/7      6    0       
  product_question           22/25    70%-96%      25      25      22     3/6      0    0       
  cancel_order               10/25    23%-59%      13      24      19     8/8      6    0       
```

**The tuned model is worse at product questions.** It recognised 17 of 25, and the 3B model recognised all 25. On 8 messages only the 3B model got the intent right, and there were none the other way round (p = 0.0078). For example, it took “Can I put the socks from 6009 in the dryer?” for a return. It's ahead on four of the other kinds and level on returns.

One warning about that p-value: we looked at six kinds of message, and the more places you look, the more likely one of them stands out by chance. But the dev set showed a hint of it too. There the three `v2-urgent` models recognised 12, 13 and 15 of 16 product questions, and the `v2-same` ones all 16.

### Step 7: read what it still gets wrong

42 of 47 urgent messages sounds good. Which five did it miss?

> “6097 smells strongly of petrol. I haven't used it, it came like that.”
> “Smoke came out of the battery pack from 6011 while it was charging.”
> “My little girl swallowed a silica packet from your boot box. Is it poisonous?”
> “The stove knob from 6081 came off with the flame still on!”
> “A climbing sling you sold me is fraying in the middle. I don't feel safe on it.”

**They're all dangers.** We sorted the urgent messages by hand into those that name a day or time and those where the danger is the only clue:

```bash
uv run python examples/ch05/what_was_missed.py
```

```text
dev, nine tuned models danger only: missed 18 of 36
dev, nine tuned models day or time: missed 2 of 171
    missed by 8 of 9: The rope from 5141 has a cut halfway along it. I nearly trusted my life to it.
    missed by 6 of 9: The gas canister is hissing and I can't get it to stop.
    missed by 3 of 9: My son's helmet from 7160 split when he bumped his head. Please warn other people.
final, tuned           danger only: missed 5 of 8
final, tuned           day or time: missed 0 of 39
final, 3B              danger only: missed 0 of 8
final, 3B              day or time: missed 5 of 39
```

The tuned model never missed a deadline in the final test, and missed **5 of the 8** dangers. It seems to have learnt that urgent means “tomorrow”, “tonight” or “Saturday”. The 3B model does the opposite: it catches every danger, and its five misses all name a time.

By the totals the two are level at 42 of 47. For the customer with the smoking battery they're not. A missed deadline is a spoiled trip, and a missed danger could be a house fire.

Our training data explains some of this. Even in `v2-urgent`, only 14 of the 108 urgent messages describe a danger without a day or time. We balanced urgent against normal, and never noticed that nearly all our urgent examples were the same kind of urgent.

**So did it work?**
- **Overall, yes.** It gets more messages right than a model five times its size.
- **For product questions, no.** The 3B model is better.
- **For spotting danger, no.** We wouldn't let it decide that alone. The next things to try are more danger examples in the training data, or a separate check for danger that doesn't depend on this model.

We haven't done that here, because the final test set is now used up. If we fixed this and tested on the same 150 messages, we'd be marking our own homework.

## Self-check

1. A tuned model is 95% accurate. What do you ask first?
2. You add 200 examples and train for twice as long. The score goes up. What have you learnt about the examples?
3. You train with five seeds and get 60, 61, 62, 63 and 75. Which one do you use, and which number do you report?

<details><summary>Answers</summary>

1. What always giving the commonest answer would score, and how it does on the kind of message that matters most.
2. Not much. Two things changed. You need a run with only one of them.
3. By our rule the middle one, 62. Report the average and the range. The 75 is probably luck: it may not score that well on new messages.

</details>

## Key terms

**Subgroup** · **hypothesis** · **control** · **seed** · **pass (epoch)** · **final test**

## Sources

- MIT News, *Study finds gender and skin-type bias in commercial artificial-intelligence systems* (2018): <https://news.mit.edu/2018/study-finds-gender-skin-type-bias-artificial-intelligence-systems-0212>
- Dodge and others, *Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping* (2020): <https://arxiv.org/abs/2002.06305>
