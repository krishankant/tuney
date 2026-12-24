# 03 · How training works

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [02 Training data](02-training-data.md)** · **Next: [04 LoRA and QLoRA →](04-lora-and-qlora.md)**

---

Training sounds mysterious, but one step of it fits on a napkin. In this chapter you train a model with 359 numbers in it, by hand, on Kestrel's real training messages. You'll see it learn, see it go wrong when the steps are too big, and see it start memorising when it trains for too long. The same three things happen in a model with 600 million numbers.

This chapter runs on any computer.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Weight** | One of the numbers inside a model. Another word for a parameter. | `model.weights` |
| **Loss** | How surprised the model is by the right answers, as one number. Lower is better. | `loss` in `tuney/tiny/words.py` |
| **Slope** | For one weight: does the loss rise or fall if the weight goes up, and how fast? The usual name is **gradient**. | `slope` |
| **Step** | Nudge every weight a little in the direction that lowers the loss. | `step` |
| **Learning rate** | How big each nudge is. | `rate` |
| **Overfitting** | Getting better at the training examples while getting worse at new ones. Also called memorising. | the last table below |

## 1. The idea in one sentence

**Show the model an example, measure how surprised it is by the right answer, nudge every number to make it less surprised, and repeat.**

## 2. An analogy: walking downhill in fog

You're on a hillside in thick fog and want to reach the bottom. You can't see the valley, but you can feel which way the ground slopes under your feet. So you take a step downhill, feel again, and step again.

- Your height is the **loss**.
- The slope under your feet is the **gradient**.
- The length of your stride is the **learning rate**. Tiny steps take all day. Giant leaps can carry you across the valley and up the other side.

**Where the analogy breaks:** you only care about reaching the bottom. In training, the very bottom is often a bad place to be: that's where the model has memorised its examples. We'll stop before then.

## 3. The generic architecture

```mermaid
flowchart LR
    E[(Training<br/>examples)] --> M[Model]
    M --> G[Its guess]
    E --> A[Right answer]
    G --> L[Loss:<br/>how surprised?]
    A --> L
    L --> S[Slope for<br/>every weight]
    S -->|nudge by the<br/>learning rate| M
    M -.->|now and then| V[Loss on messages<br/>it never trains on]
```

*In words:* the model guesses, the loss compares the guess with the right answer, and the slope says which way to nudge each weight. That circle is one step. From time to time we also measure the loss on messages the model never trains on. No nudging happens there: it only tells us whether the learning carries over.

## 4. A real example: when a 175-billion-weight model ran off the road

In 2022 Meta released OPT-175B along with an unusually open account of training it. More than once the loss stopped falling and shot upwards, which is called divergence. Their fix is the one you'll see below: "When the loss diverged, we found that lowering the learning rate and restarting from an earlier checkpoint allowed for the job to recover and continue training." (A checkpoint is a saved copy of the weights.)

So even a team with about a thousand GPUs watches the loss, and turns down the learning rate when it jumps.

## 5. Tutorial: train 359 numbers

Our tiny model does one part of Kestrel's job: is this message urgent? It has one weight for each of the 358 different words in the training messages, plus one that's added to every message. To judge a message it:

1. adds up the weights of the words in it;
2. squashes the total into a chance between 0 and 1. A total of 0 means 50%, a big positive total means nearly certain it's urgent, and a big negative one nearly certain it isn't.

All weights start at 0, so at first every message gets 50%.

### One step, by hand

Take a single training message, “tomorrow”, which is urgent. Two weights matter: the one for “tomorrow” and the one added to every message. Both are 0.

1. **Guess.** Total 0 + 0 = 0, so the chance of urgent is 0.5.
2. **Loss.** The loss is −log(the chance given to the right answer) = −log(0.5) = **0.693**. (This is the natural logarithm, `math.log` in Python.) If the model had said 0.99 the loss would be 0.01. If it had said 0.01, the loss would be 4.6. Being confidently wrong costs a lot.
3. **Slope.** For this kind of model it's simply guess − answer = 0.5 − 1 = −0.5 for each word that's present. Negative means: raise this weight and the loss falls.
4. **Nudge.** New weight = old weight − learning rate × slope. With a learning rate of 1: 0 − 1 × (−0.5) = **0.5**, for both weights.
5. **Guess again.** Total 0.5 + 0.5 = 1, which squashes to 0.73. The loss is now −log(0.73) = **0.313**.

One step took the loss from 0.693 to 0.313. Here is that in code, for many messages at once. The first function measures the loss:

```python title="tuney/tiny/words.py"
def loss(model: WordModel, examples: list[Example]) -> float:
    """The average surprise: -log of the chance the model gave the right answer."""
    score = model.scores([e.message for e in examples])
    return float(np.mean(np.logaddexp(0, score) - answers(examples) * score))
```

It uses a rearranged formula because the plain one overflows for very large totals. And this is the slope: the miss for each message, shared out to the words in it.

```python title="tuney/tiny/words.py"
    def slope_from(self, table: np.ndarray, right: np.ndarray) -> np.ndarray:
        miss = squash(table @ self.weights) - right
        return table.T @ miss / len(right)
```

### Watch it learn

Now all 102 training messages, 200 steps:

```bash
uv run python examples/ch03/watch_it_learn.py
```

```text
A good rate (learning rate 1.0)
 step  training loss  dev loss  urgent caught
    0          0.693     0.693           0/23
    1          0.550     0.578           0/23
    2          0.500     0.546           0/23
    5          0.435     0.515           0/23
   10          0.366     0.487           0/23
   30          0.219     0.426           4/23
  100          0.085     0.378           9/23
  200          0.044     0.375          10/23

359 weights. The highest and lowest:
  urgent: tomorrow +1.71, today +1.65, this +1.50, and +1.40, need +1.28, we +1.18
  normal: back -0.85, cancel -0.76, of -0.73, no -0.71, the -0.70, how -0.67
```

`dev loss` is measured on the 98 dev messages, which it never trains on.

**How to read it:**
- **Both losses fall.** What it learns from 102 messages helps with messages it has never seen.
- **The weights make sense.** “Tomorrow” and “today” push towards urgent, and “cancel” and “back” push towards normal. Nobody wrote those rules.
- **Some of it is luck.** “And” isn't a sign of urgency. It just happened to appear in a lot of the urgent training messages. With only 20 urgent examples, the model can't tell a real clue from a coincidence.
- **Look at the first ten steps.** The loss almost halves while the model catches **none** of the 23 urgent messages. It first learns the easiest thing there is to learn: most messages are normal. **A falling loss doesn't mean the model has learnt what you care about.** Remember that in chapter 05.

### Steps that are too big

The same model and the same messages, with a learning rate 30 times larger:

```text
Too high (learning rate 30.0)
 step  training loss  dev loss  urgent caught
    0          0.693     0.693           0/23
    1          3.065     3.679           0/23
    2          0.170     0.660           3/23
    3          0.422     0.843          20/23
    4          1.664     2.576           0/23
    5          0.046     0.488          17/23
   10          0.007     0.431          13/23
```

The first leap takes the loss from 0.69 to **3.07**, much worse than knowing nothing. Then it lurches: at step 3 it calls more than half of the 98 messages urgent, and at step 4 none. This is what “the loss is jumping about” looks like.

This tiny problem is forgiving, and it settles down by step 10. A large model may not: its numbers can grow until they overflow, and then the run is lost. That's why Meta went back to a saved copy.

### Training for too long

Back to the good rate, but keep going:

```text
Too long (learning rate 1.0)
 step  training loss  dev loss  urgent caught
  200          0.044     0.375          10/23
 1000          0.009     0.407          11/23
 3000          0.003     0.442          11/23
10000          0.001     0.485          11/23
30000          0.000     0.528          12/23
```

The training loss goes to zero: the model is now almost certain about every message it trained on. The dev loss **rises**, from 0.375 to 0.528, past where it stood after 5 steps. That's overfitting. The number of urgent messages caught barely changes, so what grows is mostly its confidence when it's wrong.

The cure is to watch the loss on messages outside the training set, and stop when it stops falling. More varied examples help too.

### The same loop, in a language model

A language model writes one token at a time. For each position it gives every token in its vocabulary a chance of coming next. So its loss is the same idea: −log(the chance it gave the right next token), averaged over the tokens of the right answer.

| Loss | Chance given to the right token, typically |
| --- | --- |
| 2.3 | 10% |
| 0.69 | 50% |
| 0.11 | 90% |
| 0.01 | 99% |

When we train on “Order 1042 came torn, I leave Friday”, the right answer is the JSON record, and only the JSON counts towards the loss. We don't want the model to learn to write customers' messages.

Two things differ at that size. There are far too many weights to work out by hand, so the computer finds every slope by working backwards through the model, which is called **backpropagation**. And it takes a step after each message or small group, not after all of them.

## Self-check

1. A model gives the right answer a chance of 0.2. Is its loss higher or lower than one that says 0.5?
2. The training loss is falling nicely and the validation loss has started to rise. What is happening, and what do you do?
3. After 10 steps the loss has almost halved. Why isn't that enough to say the model spots urgent messages?

<details><summary>Answers</summary>

1. Higher: −log(0.2) = 1.61 against 0.69. The less likely it thought the right answer was, the bigger the surprise.
2. It's memorising the training examples. Stop there, or go back to the earlier weights, and consider adding more varied examples.
3. Most messages are normal, so saying “probably normal” to everything already lowers the loss. Count the urgent messages it catches.

</details>

## Key terms

**Weight** · **loss** · **slope (gradient)** · **learning rate** · **divergence** · **overfitting** · **backpropagation**

## Sources

- Zhang and others, *OPT: Open Pre-trained Transformer Language Models* (2022): <https://arxiv.org/pdf/2205.01068>, and as a web page: <https://ar5iv.labs.arxiv.org/html/2205.01068>
- Google, *Machine Learning Crash Course: learning rate*: <https://developers.google.com/machine-learning/crash-course/linear-regression/hyperparameters>
