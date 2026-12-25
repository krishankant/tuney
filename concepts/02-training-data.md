# 02 · Training data

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [01 Baseline first](01-baseline-first.md)** · **Next: 03 How training works** (coming)

---

A fine-tuned model learns whatever its examples show, including their gaps and mistakes. So most of the work in fine-tuning isn't training. It's deciding what a right answer is, writing examples that cover the job, and keeping the test messages out of them. This chapter does all three, and then breaks the last rule on purpose to show what happens.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Label** | The right answer written beside an example. | `intent`, `order_id`, `urgency` |
| **Labelling rules** | A page that says how to label, so two people give the same answer. | `data/LABELLING.md` |
| **Training set** | The examples the model learns from. | `data/train-v1.jsonl` |
| **Validation set** | A few messages used during training, to see whether it's still helping. | `data/valid.jsonl` |
| **Development (dev) set** | Messages you test on again and again while making choices. | `data/dev.jsonl` |
| **Final test set** | Messages kept sealed until you report a result. | `data/final.jsonl` |
| **Balance** | How many examples there are of each kind. | `tuney data check` |
| **Leak** | A test message, or a near copy, that got into the training set. | `leaks()` in `tuney/data/check.py` |

## 1. The idea in one sentence

**The examples are the specification: the model learns what they show, not what you meant.**

## 2. An analogy: revising for an exam

A student revises from past papers. If the papers cover the whole course, they learn the course. If one topic appears once, they'll be weak on it. And if tomorrow's exam paper is in the pile, they'll score brilliantly and have learned nothing.

**Where the analogy breaks:** a student who meets a strange question can stop and ask what it means. A model never says that your examples contradict each other. It just learns the contradiction.

## 3. The generic architecture

```mermaid
flowchart TD
    R[Labelling rules] --> W[Write and label messages]
    W --> T[(Training)]
    W --> V[(Validation)]
    W --> D[(Dev)]
    W --> F[(Final test: sealed)]
    T & V & D & F --> C{Leak check:<br/>any near copies<br/>across sets?}
    C -->|yes| X[Rewrite the copy]
    X --> C
    C -->|no| OK[Ready to train]
```

*In words:* the rules come first, and every message is labelled by them. Each message goes into exactly one set. A check compares all the sets, and any near copy is rewritten before training starts.

## 4. A real example: small and careful can be enough

How many examples do you need? The LIMA study (Zhou and others, 2023) fine-tuned a large model on "only 1,000 carefully curated prompts and responses". They report that the model did well at "learning to follow specific response formats from only a handful of examples in the training data".

Two cautions before copying that number. LIMA started from a 65B model, about a hundred times bigger than ours. And its examples were chosen with great care: the lesson is about care, not about 1,000. We start with 102, look at what goes wrong, and add what's missing.

## 5. Tutorial

Nothing here needs a model, so it runs on any computer.

### Step 1: write the rules before the labels

Is this message urgent? *“It's been nine days. What's happening with 5012?”* The customer is annoyed, but names no deadline and no danger. Two people could easily disagree, and then the model would learn a mixture of both opinions.

So `data/LABELLING.md` settles it before any labelling: `high` means the customer needs something in the next few days, or describes a danger. Time already waited doesn't count, and neither does an angry tone. That message is `normal`.

Rules also settle the overlaps. *“It arrived cracked, I want a refund”* is about damage and a refund. The rule is to label the cause, so it's `damaged_item`.

### Step 2: one message per line

```json
{"id": "t1-035", "message": "The tent pole in order 1209 was snapped when I opened the box.", "intent": "damaged_item", "order_id": "1209", "urgency": "normal"}
```

The loader refuses anything that breaks the format, and says where:

```python title="tuney/data/__init__.py"
    if row["urgency"] not in URGENCIES:
        return f"urgency must be high or normal, not {row['urgency']!r}"
```

This is worth being strict about. A stray `"High"` in the training file would teach the model a third answer that your software doesn't expect.

### Step 3: check the balance

```bash
uv run tuney data check
```

```text
dev: 98 messages, 23 urgent, 42 without an order id
   cancel_order 17, damaged_item 17, order_status 16, product_question 16, return_request 16, wrong_item 16
final: 150 messages, 47 urgent, 60 without an order id
   cancel_order 25, damaged_item 25, order_status 25, product_question 25, return_request 25, wrong_item 25
train-v1: 102 messages, 20 urgent, 40 without an order id
   cancel_order 17, damaged_item 17, order_status 17, product_question 17, return_request 17, wrong_item 17
valid: 12 messages, 3 urgent, 7 without an order id
   cancel_order 2, damaged_item 2, order_status 2, product_question 2, return_request 2, wrong_item 2
0 leaks between sets
```

Look at `train-v1`. The intents are perfectly even, with 17 of each. Urgency isn't: 20 of 102 messages are urgent, about one in five.

Is that a problem? It may be close to what a real shop sees, and a training set doesn't have to be split evenly. But a model that always answered `normal` would be right on 82 of these 102 examples. Write down what you expect that to do to the trained model. Chapter 05 finds out.

### Step 4: look for shortcuts

Counting labels isn't enough. Look at how the messages are worded too:

| | Cancellations | that contain the word “cancel” |
| --- | --- | --- |
| Training | 17 | 12 |
| Dev | 17 | 3 |

In the training set, “cancel” nearly gives the answer away. In the dev set, customers say things like *“Hold fire on 7240 please”*. A model could learn the word instead of the idea, and only a dev set with different wording would show it. This is another weakness of `train-v1` that we're leaving in for now, so that you can see its effect.

### Step 5: what a leak does

Here's the exam-paper mistake. To show it clearly, we use **Copycat**, a labeller that can't learn anything. It finds the most similar message it has seen and copies that label:

```python title="tuney/data/copycat.py"
        nearest = max(self.examples, key=lambda e: similarity(message, e.message))  # a tie goes to the earlier one
```

The script slips 20 of the 98 dev messages into the training data. Twelve of them have an order number, and it changes that number:

```bash
uv run python examples/ch02/leak.py
```

```text
fully right
clean training data, all of dev     38/98  39%
with the leak, all of dev           53/98  54%
  only the leaked messages, before   5/20  25%
  only the leaked messages, after   20/20  100%
  only the untouched, before        33/78  42%
  only the untouched, after         33/78  42%

leak check: 20 found
  1.00  copy-dev-001  matches  dev-001
  1.00  copy-dev-006  matches  dev-006
  1.00  copy-dev-011  matches  dev-011
```

**Working through the numbers.** Copycat goes from 38 right to 53, a gain of 15. All 15 come from the 20 leaked messages, which went from 5 right to 20. On the 78 messages that didn't leak it scored 33 before and 33 after. So the headline jumped from 39% to 54%, and Copycat is no better at the job.

**A humbling side note.** Without any leak, Copycat's 38 right is level with the bigger model's 37 when that model gets no examples (chapter 01). It guesses the intent badly, 45 of 98 against 75. But it never misses an order id, because one line of code finds the four digits, and it raises few false alarms. When part of a job follows a simple rule, plain code can beat a language model at that part.

With a real model a leak is worse, because you wouldn't know. The score goes up after training, which is just what you hoped to see.

### Step 6: catch it

Twelve of the 20 copies have a new order number, so a check for identical messages would miss those. Our check ignores which digits a number has, ignores case and punctuation, and then compares three-letter groups:

```python title="tuney/data/check.py"
def similarity(a: str, b: str) -> float:
    """Shared groups divided by all groups: 1.0 is the same text, 0.0 shares nothing."""
    x, y = trigrams(a), trigrams(b)
    return len(x & y) / len(x | y)
```

**A tiny example.** “cat” against “cats”: the first has one group, `cat`. The second has two, `cat` and `ats`. They share one group out of two different ones, so the similarity is 1 ÷ 2 = 0.5.

Anything from 0.6 up is reported. That limit is a judgement call. It earned its place while this course was being written. The final test set contained “cancel order 6035”, and the check matched it at 0.63 with a training message, “Please cancel order 1083.” We reworded it.

The check has a blind spot: it compares letters, not meaning. “Where's my parcel?” and “Has my package been sent?” ask much the same thing and share very little. Writing the sets separately, with different wording, matters as much as the check.

### Why two test sets?

Every time you look at the dev results and change something, you fit your choices to those messages a little. After ten rounds, a good dev score partly means “we tuned it until these 98 worked”. So 150 more messages stay sealed:

```bash
uv run tuney eval --set final --out peek
```

```text
The final test set is sealed: only a chapter's final result may use it. Add --final if this is one.
```

The set also stays sealed until a person has dealt with every label. The messages and labels in this course were drafted by an AI model, and a test is only as good as its answers. You can check them one at a time with `uv run tuney data review final`, or accept the rest unchecked with `--accept-rest`, which the lab records as exactly that.

**In this course, a person checked 8 of the 150 labels and accepted the other 142 without checking each one.** So an error the model made in drafting the labels could still be there. Keep that in mind when chapter 05 uses this set. If you check them all yourself, your result is worth more than ours.

> If you run `tuney data check` on the finished course, you'll also see `train-v2` and `valid-v2`, which chapter 05 adds, and `final2`, a fresh test set for chapters 07 and 09.

## Self-check

1. Your training set has 500 messages and your test score is 97%. What do you check before celebrating?
2. A colleague labels “I NEED THIS NOW!!!” as `high`. By our rules, are they right?
3. Why does the leak check ignore order numbers?

<details><summary>Answers</summary>

1. Whether any test messages, or near copies, are in the training set. Then whether one common answer explains the score.
2. No. It names no time and no danger, so it's `normal`. If the shop disagrees, change the rule first and then relabel every message by the new rule.
3. Two messages that differ only by order number teach the same thing. Counting them as different would hide the leak.

</details>

## Key terms

**Label** · **labelling rules** · **training, validation, dev and final test sets** · **balance** · **leak**

## Sources

- Zhou and others, *LIMA: Less Is More for Alignment* (2023): <https://arxiv.org/abs/2305.11206>
