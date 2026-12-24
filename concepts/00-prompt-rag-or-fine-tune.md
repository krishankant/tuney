# 00 · Prompt, RAG or fine-tune?

**[← Course plan](../COURSE_PLAN.md)** · **Next: [01 Baseline first →](01-baseline-first.md)**

---

When a language model gives bad answers, there are three common ways to fix it: tell it more clearly what to do, give it the facts it's missing, or train it further. They fix different problems. Pick the wrong one and you can spend weeks on training to fix something one sentence would have solved. This chapter shows how to tell which problem you have.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Language model** | A program that has read a huge amount of text and continues whatever text you give it. | Everywhere |
| **Parameters** | The numbers inside the model that decide what it says. “0.6B” means about 0.6 billion of them. | The model's name, `Qwen3-0.6B` |
| **Prompt** | The text you send: your instructions plus the question. | `tuney/prompt.py` |
| **Token** | A piece of text, often a short word or part of one. Models read and write in tokens. | The reply length limit |
| **RAG** | Retrieval-augmented generation: find the right document first, then put it in the prompt. | Problem 2 below |
| **Fine-tuning** | Continuing a model's training on your own examples, which changes its parameters. | Chapters 03 onwards |
| **Hallucination** | A confident answer that isn't true. | Problem 2 below |

## 1. The idea in one sentence

**A prompt changes what the model is asked, RAG changes what it can see, and fine-tuning changes how it behaves by default.**

## 2. An analogy: a new person at the counter

A shop hires someone new.

- **A prompt is a note on the counter:** “Keep it short, and ask for the order number.” It works at once, and you can rewrite it any time.
- **RAG is the policy folder.** They look up the returns page before answering. When the policy changes, you change the page.
- **Fine-tuning is weeks of practice.** After sorting hundreds of letters into six trays, they do it quickly, without the note.

**Where the analogy breaks:** a person who practises sorting letters still remembers how to talk to customers. A model can get worse at other things while it gets better at yours. Chapter 06 checks for that. And a person knows roughly what they don't know, while a model often doesn't.

## 3. The generic architecture

```mermaid
flowchart TD
    A[The answers are wrong] --> B{Would a clear instruction<br/>and a few examples fix it?}
    B -->|yes| P[Improve the prompt]
    B -->|no| C{Is it missing facts,<br/>or facts that change?}
    C -->|yes| R[Give it the document: RAG]
    C -->|no| D{Is it one narrow job,<br/>done often, with right answers<br/>you can check?}
    D -->|yes| F[Fine-tuning is worth testing]
    D -->|no| G[Use a stronger model,<br/>or make the job smaller]
```

*In words:* start with the cheapest fix. If a clearer instruction works, stop there. If the model lacks facts, show it the facts. Only when the job is narrow, repeated and checkable, and the first two haven't been enough, is fine-tuning worth testing. If none of these fits, use a stronger model or split the job up.

The three can be combined. A tuned model still gets a prompt, and it can still be shown documents.

## 4. A real example: why not teach the model your facts?

It's tempting to fine-tune a model on your price list or policies. Researchers tested what happens when training examples contain facts the model didn't already know (Gekhman and others, 2024). They found that models "struggle to acquire new factual knowledge through fine-tuning", learning such examples more slowly than ones that match what they already know. As the new facts were eventually learned, "they linearly increase the model's tendency to hallucinate".

Their experiment was a controlled one, on question answering without documents, so it doesn't prove that every project will see the same. But it points the same way as common sense: a price that changes in March shouldn't be stored in a model trained in February.

## 5. Tutorial: three problems, one small model

You need an Apple Silicon Mac to run this one. If you don't have one, read along: the output below is real.

```bash
uv sync --extra mlx
uv run python examples/ch00/three_problems.py
```

The first run downloads the model, about 350 MB. It's `Qwen3-0.6B`, squeezed to 4 bits per parameter so that it fits easily on a laptop. (Chapter 08 explains the squeezing.)

### Problem 1: the tone is wrong

A customer writes: *“My tent is three days late. What's going on?”* With only “You answer customers of Kestrel Outfitters, an outdoor shop”, the model says:

```text
Hello! I'm glad to hear that your tent is three days late. It's a common issue when you're
trying to set up your tent in the wilderness. Here's what you can do:

1. **Check the Weather**: If it's raining or getting too hot, you might need to adjust ...
```

It then repeats the weather advice until it hits the reply limit. Now the same model, with an instruction that says what a good reply looks like:

```python title="examples/ch00/three_problems.py"
print("better prompt: ", ask("You answer customers of Kestrel Outfitters, an outdoor shop. Reply in at most two short, "
                             "friendly sentences: say sorry, then ask for the order number. Promise nothing.", late))
```

```text
Sorry, we're sorry for the delay. Could you please check the order number?
```

It isn't elegant, and it says “check” where it should say “send”. But it is short, polite and on topic. **One sentence of instruction did that, with no training.**

### Problem 2: the facts are missing

*“How many days do I have to return a jacket, and when do the days start?”*

```text
no document:    You need to return a jacket within 24 hours of its usage, and the days start
                from the first day it is used.
with document:  You have 30 days from the day the item is delivered to return it, starting from
                the day it is delivered, not the day you ordered.
```

The first answer is a hallucination: Kestrel has no 24-hour rule. The second is right, because the returns page was in the prompt. **The model didn't get smarter. It was shown the answer.** When the policy changes, someone edits `docs/kestrel/returns.md` and the next answer changes with it.

Here we pasted in the one page we knew was right. Finding the right page among hundreds is the “retrieval” in RAG, and it's a subject of its own.

### Problem 3: the same small job, thousands of times

Every message to Kestrel has to become a small record, so that software can send it to the right team. The model gets full instructions (you can read them in `tuney/prompt.py`):

```text
The torch from 3819 flickers and then dies.
   should be {'intent': 'damaged_item', 'order_id': '3819', 'urgency': 'normal'}
   answered  {'intent': 'damaged_item', 'order_id': '3819', 'urgency': 'high'}
I won't be needing 2556, please call it off.
   should be {'intent': 'cancel_order', 'order_id': '2556', 'urgency': 'normal'}
   answered  {'intent': 'return_request', 'order_id': '2556', 'urgency': 'normal'}
fully right: 2 of 12
```

No facts are missing here: everything needed is in the message. The instructions are clear, yet only 2 of 12 records are fully right. The job is also narrow, repeated all day, and easy to check, because each message has one right record. **That makes it worth testing fine-tuning.** It doesn't mean fine-tuning will win. A better prompt or a bigger model might do just as well, and chapter 01 measures both first.

### When not to fine-tune

- **You haven't tried a good prompt with a few examples.** It takes minutes.
- **The answer depends on facts that change.** Use documents.
- **You can't say what a right answer is.** Then you can't make training examples, or tell whether training helped.
- **The job happens rarely.** A bigger model costs a little more each time, but needs no upkeep.
- **Nobody will look after it.** A tuned model needs new examples and new tests when the job changes.

## Self-check

1. A travel company's assistant quotes last year's baggage fees. Prompt, RAG or fine-tune?
2. An assistant's answers are correct but far too long. What do you try first?
3. Why is “sort messages into six types” a better candidate for fine-tuning than “write our marketing emails”?

<details><summary>Answers</summary>

1. RAG. The fees are facts that change, so show the model the current page.
2. The prompt. Say how long an answer should be, and perhaps show one good example.
3. Each message has one right type, so you can write training examples and count mistakes. A good marketing email is a matter of taste, which makes it hard to say whether training helped.

</details>

## Key terms

**Prompt** · **RAG** · **fine-tuning** · **parameters** · **token** · **hallucination**

## Sources

- Gekhman and others, *Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?* (2024): <https://arxiv.org/abs/2405.05904>
- The model used in this course, Qwen3-0.6B: <https://huggingface.co/Qwen/Qwen3-0.6B>
