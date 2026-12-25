# 09 · Capstone: was it worth it?

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [08 Compress, serve, roll back](08-compress-serve-roll-back.md)**

---

You have a tuned model, a service and a way back. Now for the question the course began with: can a tiny model, trained on our own examples, do one narrow job as well as a larger one, and is it worth the upkeep?

This chapter puts every option side by side and makes a decision. **Our answer is no, not yet.** The way we got there is more useful than the answer.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Upkeep** | The work that goes on after launch. | the second table |
| **Deal-breaker** | A failure that no average can make up for. | missed dangers |
| **Safety net** | A second, separate check beside the model. | the word check |
| **Preference tuning** | Training on which of two answers people like better. | the last section |

## 1. The idea in one sentence

**Decide with the failure that matters most in front of you, count the upkeep, and be willing to throw the model away.**

## 2. An analogy: buying a van

A van can be cheaper to run, faster and a good size, and still be the wrong one, because its brakes fail on wet roads. You don't average the brakes with the fuel economy. You check the brakes first, and only then compare the rest.

**Where the analogy breaks:** brakes have legal tests with a clear pass mark. For your model, you have to decide what counts as brakes.

## 3. The generic architecture

```mermaid
flowchart TD
    O[Every option, including<br/>no training at all] --> D{Any deal-breaker?}
    D -->|yes| X[Drop it, or fix it<br/>and test again]
    D -->|no| Q{Clearly better than<br/>the simplest option?}
    Q -->|no| S[Take the simplest]
    Q -->|yes| U{Worth the upkeep?}
    U -->|no| S
    U -->|yes| K[Keep it, with a date<br/>to look again]
```

*In words:* first rule out anything with a failure you can't accept. Then ask whether what's left clearly beats the simplest choice. Only then weigh the upkeep.

## 4. Two real examples

**One that kept it.** Checkr runs background checks on job applicants, and has to sort each record it finds into a category. Computerworld reported in 2024 that GPT-4 got 88% right overall, and 82% on the messiest 2% of records. Checkr's engineers then fine-tuned a small model with about 8 billion parameters on data collected over years. Before training anything, they also tried GPT-4 with RAG, which looks up similar past cases first. That reached 96% overall, but only 79% on the messy records. The tuned model got 97% overall and 85% on the messy ones. It answered in half a second, where the two GPT-4 setups took 15 and 7 seconds.

So against their best prompted setup the overall score rose by a single point. The gain was in the hard cases and the speed, and they only knew that because they measured the hard cases separately.

**One that was overtaken.** In 2023 Bloomberg described BloombergGPT, a 50-billion-parameter model trained on a huge collection of financial text. Within weeks, other researchers compared it with general models on financial tests. They found it "interesting to observe that both models perform better on financial NLP tasks than BloombergGPT , which was specifically trained on financial corpora". “Both models” are ChatGPT and GPT-4. The picture wasn't one-sided. On finding names in text, BloombergGPT still beat GPT-4, and smaller models fine-tuned for a single task held their own on many of the tests.

BloombergGPT was trained largely from scratch, which costs vastly more than our adapter. But the risk is the same: the general model you're comparing with keeps getting better, and yours doesn't.

## 5. Tutorial: the decision

### Step 1: everything in one table

These are the 100 fresh messages from chapter 07. One in five is a danger message, far more than a real shop would get. We chose that to test the weak spot properly.

```bash
uv run python examples/ch09/decision_table.py
```

```text
                           all three  95% range   urgent   danger   false sec per
                               right              caught   caught  alarms message
always the same answer             4     2%-10%     0/35     0/20       0        
small, untuned                    13     8%-21%    22/35    13/20      24    0.74
3B with examples                  58    48%-67%    28/35    17/20      13    1.26
tuned (chosen)                    66    56%-75%    20/35     5/20       5    0.36
tuned + word check                67    57%-75%    22/35     7/20       5    0.36
tuned, 3B for urgency             62    52%-71%    28/35    17/20      13    1.69

word check alone: 3 of 20 dangers heard, 0 ordinary messages flagged
dangers missed by both:
  One of the crampon points sheared off on the ice and I slid about ten metres.
  Your camping cooker went up like a torch when I lit it. My eyebrows are gone.
  I ordered a climbing rope and got washing line in the same bag. I only noticed when it started to give under me. 9525.
  The dog has drunk some of the boot waterproofer, is that serious?
  The hand warmer from 9513 got so hot it blistered my palm.
  You sent paraffin instead of the water-based fuel I asked for, and it flared up in my face.
  The folding knife closed on my thumb because the lock doesn't hold. Six stitches.
  My toddler has been chewing the glow stick and it's split open. Is the liquid harmful?
  I can smell petrol every time I open the cupboard with your stove bottle in it.
  My arms have come up in a rash and my lips are swelling since I put on the shirt from 9522. What's it treated with?
  The abseil device from 9501 has a sharp edge and it's shaved half the sheath off my line.
  The bike light charger gave me a jolt when I plugged it in.
  I got the seam sealer in my eye. What's in it?

all three right, danger messages apart from the 80 others:
  3B with examples   danger 16/20, others 42/80
  tuned (chosen)     danger 3/20, others 63/80
  on the 80 others: 29 to 8, p = 0.0008

tuned (chosen) against 3B with examples: 29 to 21, p = 0.3222
tuned + word check against 3B with examples: 29 to 20, p = 0.2529
```

### Step 2: look for the deal-breaker

**The overall score can't separate the two main options.** The tuned model gets 66 and the 3B model with examples gets 58 (p = 0.32). In chapter 05 the tuned model was clearly ahead, by 105 to 85 of 150. What changed is the mix of messages, and the lines near the end of the output show how:

| | 3B with examples | Tuned 0.6B |
| --- | --- | --- |
| **80 messages without a danger** | 42 right | **63 right** (p = 0.0008) |
| **20 danger messages** | **16 right** | 3 right |

We planned to report dangers separately, but thought of testing the other 80 only after seeing the results. Fifteen of those 80 are urgent because of a deadline. The tuned model caught all 15, and the 3B model missed 4.

On everything except danger, the tuned model is clearly better. On danger it collapses: it marked 5 of 20 as urgent, and the 3B model marked 17. “One of the crampon points sheared off on the ice and I slid about ten metres” is exactly the kind of message that mustn't wait in a queue.

Chapter 05 explained why. Only 14 of our 108 urgent training messages describe a danger with no date. The 3B model has read far more of the world than our 270 examples, and seems to know a danger when it sees one.

**Now look at the untuned small model: it caught 13 of the 20.** Some of those are lucky hits, because it calls a lot of things urgent, including 24 of the 65 messages that aren't. But the tuned model catches fewer dangers with every seed: 9, 5 and 6. For the one we chose, the difference is 10 messages to 2 (p = 0.039). For the other two it could be chance. So training may not only have failed to teach danger. It seems to have pushed out some of what the model already had, by teaching it that urgent means a date. That's chapter 06's lesson, inside the very job we trained for.

### Step 3: try a safety net

Before writing the fresh test set, we wrote a simple word check to stand beside the model (`tuney/danger.py`). It looks for words such as “smoke”, “burnt” and “swallowed”, and for safety kit in the same message as a word like “cracked”. On the training messages it looked good: it heard 10 of the 14 dangers that come without a date, and raised no false alarms.

**On fresh messages it heard 3 of 20.** Look at the list it missed. “Went up like a torch”. “My eyebrows are gone”. “Six stitches”. “Blistered my palm”. People describe danger in far more ways than our list allowed for.

This surprised us, and it's the clearest demonstration in the course of why fresh tests matter. The rule looked good on the messages we had in front of us when we wrote it. It didn't recognise danger. It recognised *those sentences*.

We didn't go back to improve the list. With the test messages in view, we'd only be learning these sentences too.

**What about using both models?** The line “tuned, 3B for urgency” takes the urgency from the 3B model and the rest from the tuned one. It catches 17 of 20 dangers and gets 62 right, but now you run two models for a result no clearer than the 3B model alone. We thought of this after seeing the results, so treat it as an idea to test, not a finding.

### Step 4: count the upkeep

| | 3B with examples | Tuned 0.6B |
| --- | --- | --- |
| Time per message | 1.26 s | **0.36 s** |
| Memory while running | 2.3 GB, as shown by `ollama ps` | **about 0.6 GB** |
| Labelled messages needed | 6 examples, and a test set | 270 for training, 40 for validation, and a test set |
| When a rule changes | edit the prompt, test again | relabel, retrain, test again |
| When a better model appears | swap it in, test again | retrain on the new one, test again |
| Extra machinery | none | adapter versions, canary, roll back |

The two models run in different programs, so the times compare whole setups, not only the models. Is the speed worth it? Suppose the shop gets 500 messages a day (*illustrative*). The 3B model needs 500 × 1.26 s = 630 s, about ten minutes a day. The tuned model needs three. Nobody would notice. With a million messages a day it would be another story.

### Step 5: decide, and write it down

> **Decision: drop the tuned model for now. Use the 3B model with examples.**
>
> **Why:** the tuned model misses 15 of 20 danger messages, and we can't accept that. It's clearly better on the rest, but our volume is too small for its speed to matter.
>
> **Known weaknesses of what we chose:** it gets only 58 of 100 completely right, and raises 13 false alarms. It still misses 3 of 20 dangers, one of them a drowsy husband after a stove was lit inside a tent, so nobody should rely on it alone to spot danger. And it misses 4 of 15 deadlines, where the tuned model misses none. A person should confirm what it does with cancellations, where it got just 3 of 15 right.
>
> **What would change our minds:** a version trained with many more kinds of danger message that catches at least 17 of 20 on a *new* test set and stays ahead on the rest. Or a volume so high that speed matters.
>
> **Look again:** when either happens, or in six months.

The deal-breaker is a judgement, and we made it after seeing the results. A reader with different priorities might keep the tuned model and have a person scan every message for danger. What matters is that the reason is written down, where someone can disagree with it.

**Was the work wasted?** No. The labelling rules, the test sets and the canary are just as useful with the model we kept, and so is what we now know about it. Most of the value was in the measuring.

### What this course can't tell you

- **All the messages were written by an AI model**, and nearly all the labels were never checked by a person. Real customers will surprise both models.
- **One small model, one job, one laptop.** A stronger student might not lose sight of danger.
- **One label is debatable.** “The gas cartridge won't stop hissing… How do I make it safe?” is labelled a product question, and our reviewer would call it a damaged item. We don't change a sealed test after scoring it. It would move the 3B model from 58 to 57, and the tuned model not at all.
- **We never retrained to fix danger.** We expect more varied examples to help, but we haven't shown it. It's the best next exercise, and you have everything you need for it.

## If you fine-tune for real: other tools

We used `mlx-lm` because it runs on an Apple laptop. The ideas carry over directly:

- **Hugging Face PEFT** is the common choice with PyTorch. Its documentation describes adapting large models "without fine-tuning all of a model’s parameters because it is prohibitively costly". LoRA is one of several methods it offers.
- **Unsloth** is built to make training faster and use less memory. It says it trains models twice as fast with 70% less graphics memory. We haven't tested that.
- **Cloud services** train and host the model for you. That's what Checkr used. You save the machinery and pay by use, and your data leaves your computer.

**What about RLHF and DPO?** We trained on right answers. Preference tuning trains on *pairs*: here are two answers, and this one is better. It suits jobs where there's no single right answer, such as tone or helpfulness. Reinforcement learning from human feedback (RLHF) first trains a second model to score answers. Direct Preference Optimization (DPO) skips that model and learns from the pairs directly. For sorting messages into six boxes, you need neither.

## Self-check

1. Your tuned model scores 91% and the prompted one 84%. What do you ask before switching?
2. A keyword rule catches every fraud case in your training data. How good is it?
3. Name two parts of a fine-tuning project that keep their value even if you throw the model away.

<details><summary>Answers</summary>

1. Is the difference bigger than chance? Is either one bad at the kind of case that matters most? Is it worth the upkeep?
2. You don't know. Test it on cases it wasn't written from. Ours went from 10 of 14 to 3 of 20.
3. The labelling rules, the test sets, the canary, and what you've learnt about the failures.

</details>

## Key terms

**Upkeep** · **deal-breaker** · **safety net** · **preference tuning**

## Sources

- Computerworld, *Checkr ditches GPT-4 for a smaller genAI model, streamlines background checks* (2024): <https://www.computerworld.com/article/3541362/checkr-ditches-gpt-4-for-a-smaller-genai-model-streamlines-background-checks.html>
- Wu and others, *BloombergGPT: A Large Language Model for Finance* (2023): <https://arxiv.org/abs/2303.17564>
- Li and others, *Are ChatGPT and GPT-4 General-Purpose Solvers for Financial Text Analytics?* (2023): <https://arxiv.org/abs/2305.05862>, full text: <https://ar5iv.labs.arxiv.org/html/2305.05862>
- Hugging Face, PEFT documentation: <https://huggingface.co/docs/peft/index>
- Unsloth: <https://github.com/unslothai/unsloth>
- Rafailov and others, *Direct Preference Optimization* (2023): <https://arxiv.org/abs/2305.18290>
