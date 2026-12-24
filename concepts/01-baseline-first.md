# 01 · Baseline first

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [00 Prompt, RAG or fine-tune?](00-prompt-rag-or-fine-tune.md)** · **Next: [02 Training data →](02-training-data.md)**

---

Before training anything, find out how good you already are. This chapter measures two untuned models on the same 98 messages, with and without examples in the prompt. It also shows two ways a score can fool you, both of which happened to us while making this course. At the end you'll have one number that a tuned model has to beat.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Baseline** | The score of the simplest reasonable setup, measured first. | `runs/ch01-*.jsonl` |
| **Zero-shot** | The prompt has instructions but no worked examples. | `--shots zero` |
| **Few-shot** | The prompt also shows a few worked examples. Ours shows six. | `--shots few` |
| **Raw reply** | Exactly what the model wrote, before any tidying. | The `text` in a run file |
| **All three right** | Intent, order id and urgency are all correct. | `all three` column |
| **Urgent caught** | Of the messages that really are urgent, how many the model called `high`. | `urgent caught` column |
| **False alarm** | A `normal` message the model called `high`. | `false alarms` column |
| **Cut off** | The model hit the reply limit before it finished. | `cut off` column |
| **95% range** | The scores that would be reasonable given only this many messages. | `wilson` in `tuney/grade/stats.py` |

## 1. The idea in one sentence

**Measure the best setup you can get without training, read its mistakes, and make that the number to beat.**

## 2. An analogy: weigh yourself before the diet

If you start a diet without stepping on the scales first, you'll never know if it worked. If the scales are broken, it's worse: you'll believe a number that's wrong.

**Where the analogy breaks:** your weight is one number. A model can improve on one kind of message while getting worse on another, and the total hides it. So we look at several numbers, and at the replies themselves.

## 3. The generic architecture

```mermaid
flowchart LR
    S[(98 labelled<br/>messages)] --> P[Prompt:<br/>zero or few examples]
    P --> M1[Small model, 0.6B]
    P --> M2[Bigger model, 3B]
    M1 --> R[(Saved raw replies)]
    M2 --> R
    R --> G[Grader]
    S --> G
    G --> T[Scores, side by side]
    R --> E[A person reads<br/>the wrong ones]
```

*In words:* every setup answers the same messages. The raw replies are saved to a file before anything is scored. The grader compares the saved replies with the right labels. A person also reads the wrong replies, because a score says how many were wrong but not why.

Saving first matters. If you find a mistake in the grader, you fix it and score again, without running the model again.

## 4. A real example: read the replies

Hamel Husain, who helps companies test their AI products, describes his work on Lucy, a real-estate assistant, in a widely read post. His advice is blunt: "You must remove all friction from the process of looking at data", and "You can never stop looking at data". His team built its own viewing tool so that everything needed to judge a reply was on one screen.

Our version is much smaller, but the principle is the same. Both of the traps below were invisible in the score and obvious in the replies.

## 5. Tutorial

### Run the four setups

With an Apple Silicon Mac, the `mlx` extra and Ollama running `llama3.2:3b`:

```bash
bash examples/ch01/baseline.sh
```

Without them, use the replies saved with the course. Scoring needs no model:

```bash
uv run tuney score runs/ch01-small-zero.jsonl runs/ch01-small-few.jsonl runs/ch01-big-zero.jsonl runs/ch01-big-few.jsonl
```

```text
set: dev
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer        4/98     2%-10%      17      42      75    0/23      0    0       
ch01-small-zero              18/98    12%-27%      36      54      52   17/23     29   15   0.69
ch01-small-few               21/98    14%-31%      59      73      42   17/23     50    0   0.42
ch01-big-zero                37/98    29%-48%      75      79      63   21/23     33    0   1.00
ch01-big-few                 52/98    43%-63%      74      98      73   18/23     20    0   0.96
```

`small` is Qwen3-0.6B, squeezed to 4 bits. `big` is Llama 3.2 3B. Both get the same instructions, the same six examples in the “few” setups, and always pick their likeliest answer, so a rerun should give the same replies. (We reran one setup, the small model with examples: all 98 replies were identical.)

**How to read it:**
- **“Always the same answer”** gives every message the commonest value of each field. It gets 75 of 98 urgencies right while catching no urgent message at all. Remember that when an urgency score looks good.
- **The small model struggles.** Six examples took it from 18 to 21, which could easily be chance.
- **The bigger model with examples is best:** 52 of 98. It reads every order id correctly, and still gets almost half the messages wrong somewhere. It isn't best at everything: it caught 18 of 23 urgent messages, while the same model without examples caught 21, at the cost of 33 false alarms instead of 20.

### Trap 1: the reply limit

Models are given a limit on how long a reply can be. A right answer here takes about 25 tokens, so 80 sounds generous. Here's the small model with that limit:

```bash
uv run tuney score runs/ch01-small-zero.jsonl runs/ch01-small-zero-80.jsonl
```

```text
set: dev
                         all three  95% range  intent      id urgency  urgent  false  cut   sec/
                             right                                     caught alarms  off    msg
always the same answer        4/98     2%-10%      17      42      75    0/23      0    0       
ch01-small-zero              18/98    12%-27%      36      54      52   17/23     29   15   0.69
ch01-small-zero-80            6/98     3%-13%      10      21      18    5/23     11   72   0.62
```

It fell from 18 right to 6, and **72 of 98 replies were cut off**. The model wasn't worse at sorting messages. It adds keys nobody asked for, so its JSON hadn't ended when the limit hit, and half an object can't be read.

We made this exact mistake in our first trial. The untuned model scored 0 of 48, and tuning looked miraculous. With a fairer limit, and extra keys ignored, it scored 8. Tuning still helped, but by much less than we first thought. That's why the `cut off` column is always shown.

Even at 300 tokens, 15 replies are cut off. Those repeat the same lines until they hit the limit, as this one does:

```text
"product_question": "What is the correct way to handle unused crampons?",
"product_question": "What is the correct way to handle unused crampons?",
"product_question": "What is the correct way to handle unused crampons?",
```

A higher limit wouldn't rescue those, so they're the model's own failures.

### Trap 2: the almost-right answer

The bigger model without examples wrote `"order_id": "null"` for 8 messages: the word null in quotes, instead of a real `null`. Software would look up an order called “null”, so we count it as wrong. But it's a small slip that one line of code could repair. Is the baseline being treated unfairly?

We checked. With those repaired it scores 39 instead of 37, and the setup with examples is still clearly better. When a grading choice could change your conclusion, score it both ways and say so.

### Is 52 really better than 37?

Both setups answered the same messages, so compare them message by message:

```bash
uv run tuney compare runs/ch01-big-few.jsonl runs/ch01-big-zero.jsonl
```

```text
only ch01-big-few right: 21
only ch01-big-zero right: 6
p = 0.0059
ch01-big-few is better on these messages
```

**Working it through.** On most messages both were right or both were wrong, and those tell us nothing about which is better. That leaves 21 + 6 = 27 messages where only one was right.

If the two setups were equally good, each of those 27 would be a coin toss. How often would 27 fair tosses split as unevenly as 21 to 6?

1. There are 2²⁷ = 134,217,728 equally likely ways for 27 tosses to land.
2. The ways to get 6 or fewer heads: 1 + 27 + 351 + 2,925 + 17,550 + 80,730 + 296,010 = 397,594.
3. That's 397,594 ÷ 134,217,728 = 0.00296.
4. The split could be uneven in either direction, so double it: **0.0059**, about 6 times in 1,000.

That's rare enough to believe the examples really helped. We use the usual cut-off of 0.05, or 1 in 20.

Now the small model, with examples against without: 13 to 10. Coin tosses do that all the time (p = 0.68). **We can't tell them apart.**

### Read the mistakes

We read all 46 wrong replies from the best setup, and 16 from each of the others. The best setup never got an order id wrong, so its mistakes split like this:

| What went wrong | Messages | Example |
| --- | --- | --- |
| Urgency only | 22 | “One of the 6 pegs in 5247 arrived bent.” → `high` |
| Intent only | 21 | “Can you undo the order?” → `return_request`, should be `cancel_order` |
| Both | 3 | “Will the snowshoes come before the weekend?” → a product question, not urgent |

Three patterns stand out:
- **Any problem sounds urgent.** The bent peg, a frying pan instead of a kettle, three exclamation marks. That's 20 false alarms.
- **A real danger can sound calm.** “My son's helmet from 7160 split when he bumped his head” was called `normal`.
- **A question sounds like a product question.** “Who is the courier for 5461?” is about an order.

The small model has a stranger habit: **it copies or invents order numbers.** Without examples it wrote `123456` for 18 messages that contained no such number. With examples it wrote `3371` for 11 messages that don't contain it: the number comes from one of the examples in its prompt.

### The number to beat

**52 of 98, from Llama 3.2 3B with six examples.** A tuned small model has to be judged against that, not against its own untuned 18. It also has to be judged on urgent messages (18 of 23 caught) and false alarms (20), not only on the total.

Speed matters too: 0.96 seconds a message for the 3B model on this Mac, against 0.42 for the small one with the same prompt. If the small model could match 52, it would be the cheaper way to do the job.

## Self-check

1. A model is right about urgency on 75 of 98 messages. Is that good?
2. Why save raw replies instead of only the scores?
3. Setup A beats setup B on 5 messages, and B beats A on 3. Which is better?

<details><summary>Answers</summary>

1. Not by itself. Always answering `normal` gets 75 too, and catches no urgent message. Ask how many urgent ones it caught.
2. You can fix the grader and score again without the model, and you can read what went wrong. Both traps in this chapter were found by reading replies.
3. You can't tell. Eight coin tosses split 5 to 3, or more unevenly, about 73% of the time.

</details>

## Key terms

**Baseline** · **zero-shot and few-shot** · **raw reply** · **false alarm** · **cut off** · **95% range** · **paired comparison**

## Sources

- Hamel Husain, *Your AI Product Needs Evals*: <https://hamel.dev/blog/posts/evals/>
- Qwen3-0.6B: <https://huggingface.co/Qwen/Qwen3-0.6B>
- Llama 3.2 3B in Ollama: <https://ollama.com/library/llama3.2>
