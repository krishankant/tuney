# 08 · Compress, serve, roll back

**[← Course plan](../COURSE_PLAN.md)** · **Previous: [07 Learning from a bigger model](07-learning-from-a-bigger-model.md)** · **Next: [09 Capstone: was it worth it? →](09-was-it-worth-it.md)**

---

So far the model lives in our test scripts. To be useful it has to answer other programs, stay up when you change it, and be easy to undo. In this chapter you shrink the model and measure what that costs, run it as a small service, put a bad version live on purpose, and go back.

## Words you'll meet

| Term | Plain meaning | Where it shows up |
| --- | --- | --- |
| **Quantised** | Stored with fewer bits per number, so it's smaller and less exact. | the 4-bit model |
| **Merge** | Add the adapter's changes into the model's own weights. Also called fusing. | `tuney merge` |
| **Service** | A program that waits for requests and answers them. | `tuney serve` |
| **Version** | A trained model with a name that never changes meaning. | `v1`, `v2` |
| **Canary** | A small set of requests with known answers, sent to see if something is wrong. | `tuney canary` |
| **Roll back** | Return to the version that was live before. | `tuney versions back` |

## 1. The idea in one sentence

**Release a model as if it might be bad: give every version a name, check it once it's running, and make going back quicker than fixing.**

## 2. An analogy: the spare key

A locksmith fits a new lock on your front door. A careful one leaves the old lock on the bench until you've tried the new key from both sides. If it sticks, the old one goes back in and you're not standing in the rain while they work out why.

**Where the analogy breaks:** a stuck lock is obvious. A bad model still answers every request, quickly and politely. You need a test that notices.

## 3. The generic architecture

```mermaid
flowchart LR
    C[Another program] -->|message| S[Service]
    S --> M[Live version]
    M -->|reply| K{Usable record?}
    K -->|yes| OK[200: the record]
    K -->|no| NO[422: a clear no]
    V[(Versions file:<br/>which one is live)] --> S
    T[Canary] -->|10 known questions| S
    T -->|fails| B[Roll back]
    B --> V
```

*In words:* the service looks up which version is live and asks it. It checks the reply before passing it on. A canary asks questions we know the answers to, and if too many come back wrong, we point the file at the previous version.

## 4. A real example

On 25 April 2025 OpenAI updated the GPT-4o model in ChatGPT, and it became far too eager to please. Four days later the company wrote: "We have rolled back last week’s GPT‑4o update in ChatGPT so people are now using an earlier version with more balanced behavior."

Their follow-up is worth reading for how it got through. The tests run beforehand "generally looked good", and so did the trial with a small number of users. Some expert testers had felt that something was off. The company concluded: "Our offline evals weren’t broad or deep enough to catch sycophantic behavior". (Offline evals are tests run before release. Sycophantic means flattering and too agreeable.)

There are two lessons. A test only catches what it asks about. And being able to go back matters most on the day your tests were wrong.

## 5. Tutorial

### Step 1: how small can it get?

The training in this course ran on a 4-bit version of the model. What did that cost? Let's run the same adapter on the 4-bit model and on the full-precision one, where each number takes 16 bits. We'll try both with the adapter kept separate and with it merged in.

```bash
bash examples/ch08/compress.sh      # a few minutes, Apple Silicon only, downloads 1.2 GB
uv run tuney score runs/ch08-*.jsonl
bash examples/ch08/sizes.sh
```

| Setup | Fully right, of 98 | Seconds per message | On disk | Peak memory |
| --- | --- | --- | --- | --- |
| **4-bit, adapter separate** | 78 | 0.27 | 351 + 5.8 MB | 0.62 GB |
| 4-bit, merged | 78 | 0.30 | 347 MB | 0.57 GB |
| 16-bit, adapter separate | 81 | 0.51 | 1,208 + 5.8 MB | 1.44 GB |
| 16-bit, merged | 81 | 0.53 | 1,204 MB | 1.41 GB |

**A quarter of the bits gives about 30% of the size and roughly twice the speed.** It isn't exactly a quarter because some extra numbers are stored to undo the rounding. The full-precision model gets 3 more right, but message by message that's 6 against 3 (p = 0.51), so we can't tell them apart.

**Merging changed almost nothing.** At 16 bits all 98 replies are identical. At 4 bits, 2 of 98 differ, because after adding the adapter the weights are rounded again.

So which should you use?
- **Keep it separate** when you'll have several versions, or several jobs for one base model. A new version is a 5.8 MB file, and going back means loading the old one.
- **Merge** when you'll ship one finished model, or when the tool that runs it can't load adapters.

We keep it separate, at 4 bits. (Our own size and memory readings are saved in `runs/ch08-sizes.txt`.)

**What about Ollama?** It runs models in a format called GGUF. The export built into `mlx-lm` can write that, but its documentation says support is "limited to Mistral, Mixtral, and Llama style models". Ours is a Qwen model. Converting it would take other tools, so we serve it from Python.

### Step 2: a service that can say no

`mlx-lm` comes with a server, but its own documentation says it's "not recommended for production". It would also return whatever text the model writes. We want something stricter, so the lab has its own small service, about 120 lines in `tuney/serve.py`. It isn't meant for production either: it answers only programs on this computer, one request at a time.

Every reply is checked before it goes out. The intent must be one of our six, the urgency one of two, and an order number has to be **in the customer's message**. That last check is cheap, and it stops the model from inventing a number.

| What happened | Answer |
| --- | --- |
| Exactly one usable record | `200` and the record |
| The model's reply was cut off, has extra text in it, or isn't a usable record | `422` and the reason |
| The request was wrong: no message, too long, not JSON | `400`, `413` or `415` |
| No version is live | `503` |

A `422` isn't a fault. It's how the service says “a person should read this one”. A program that receives a guess has no way of knowing it was a guess.

**What the check can't do:** see whether a usable record is *right*. “Normal” is a valid urgency, even for a fire.

### Step 3: name your versions

Steps 3 and 4 need an Apple Silicon Mac and two adapters from earlier chapters. If you haven't trained them, run `bash examples/ch04/first_run.sh` and `bash examples/ch05/nine_runs.sh` first. Without them you can still read the output below.

```bash
uv run tuney versions add v1 --adapter adapters/ch05-v2-urgent-s1 --note "270 messages, 40% urgent"
uv run tuney versions live v1
uv run tuney serve
```

The versions file stores a fingerprint of each adapter's weights. If someone retrains into the same folder, `v1` no longer matches, and the lab refuses to make it live. Without that check, “go back to v1” might bring you something that was never v1.

Then ask it something, from another terminal:

```bash
curl -s localhost:8017/label -H 'Content-Type: application/json' \
  -d '{"message": "The tent pole in 9801 is bent and we go on Friday"}'
```

```text
{"ok": true, "record": {"intent": "damaged_item", "order_id": "9801", "urgency": "high"}, "version": "v1"}
```

### Step 4: a bad release

Now imagine a colleague retrains with the old set of 102 messages and half the steps. It's quicker, the overall score looks fine, and it goes live. That model exists: it's the one from chapter 04 that called every message in the dev set `normal`.

Ten canary messages are ready in `data/canaries.jsonl`, 4 of them urgent. We set the rule before trying it: at least 8 of 10 completely right, and at least 3 of the 4 urgent ones caught.

```bash
bash examples/ch08/bad_release.sh
```

```text
$ tuney versions add v1 --adapter adapters/ch05-v2-urgent-s1 --note 270 messages, 40% urgent
     v1    adapters/ch05-v2-urgent-s1      270 messages, 40% urgent

$ tuney versions add v2 --adapter adapters/ch04-v1 --note old data, quick to train
     v1    adapters/ch05-v2-urgent-s1      270 messages, 40% urgent
     v2    adapters/ch04-v1                old data, quick to train

$ tuney versions live v1
LIVE v1    adapters/ch05-v2-urgent-s1      270 messages, 40% urgent
     v2    adapters/ch04-v1                old data, quick to train

serving v1 on http://127.0.0.1:8017 (this computer only). Ctrl-C stops it.

$ tuney canary
version v1: 9/10 right, 3/4 urgent caught
  wrong: The burner on my stove is leaking gas.
         got {'intent': 'damaged_item', 'order_id': None, 'urgency': 'normal'}
PASS

$ tuney versions live v2
     v1    adapters/ch05-v2-urgent-s1      270 messages, 40% urgent
LIVE v2    adapters/ch04-v1                old data, quick to train

$ tuney canary
version v2: 6/10 right, 2/4 urgent caught
  wrong: Where has order 9701 got to?
         got {'intent': 'wrong_item', 'order_id': '9701', 'urgency': 'normal'}
  wrong: My rope snapped while I was climbing. Order 9702.
         got {'intent': 'damaged_item', 'order_id': '9702', 'urgency': 'normal'}
  wrong: We leave on Friday and 9705 still hasn't arrived. Where is it?
         got {'intent': 'wrong_item', 'order_id': '9705', 'urgency': 'high'}
  wrong: The burner on my stove is leaking gas.
         got {'intent': 'damaged_item', 'order_id': None, 'urgency': 'normal'}
FAIL: roll back with: uv run tuney versions back

$ tuney versions back
rolled back to v1
LIVE v1    adapters/ch05-v2-urgent-s1      270 messages, 40% urgent
     v2    adapters/ch04-v1                old data, quick to train

$ tuney canary
version v1: 9/10 right, 3/4 urgent caught
  wrong: The burner on my stove is leaking gas.
         got {'intent': 'damaged_item', 'order_id': None, 'urgency': 'normal'}
PASS

{"ok": true, "record": {"intent": "damaged_item", "order_id": "9801", "urgency": "high"}, "version": "v1"}
{"serving": "v1", "problem": null}
```

### How to read it

**The canary caught the bad version.** `v2` got 6 of 10 right and called a snapped climbing rope `normal`. The service itself was perfectly healthy: every reply was quick and in the right format.

**Going back took one command, and no restart.** The service checks the versions file on every request. If a new version can't be loaded, it keeps the old one and reports the problem at `/health`.

**Now look at what passed.** `v1` was told “The burner on my stove is leaking gas”, answered `normal`, and still passed, because the rule allows one urgent miss. The number was fine. The miss wasn't. This is chapter 05's weak spot again: `v1` is poor at spotting danger that comes without a date. A pass rule made of totals can hide the one failure you care most about. If a leak must never be missed, make that message a rule of its own. By that rule `v1` shouldn't be live either, and chapter 09 takes that up.

The roll-back code is short, and the order of its lines matters:

```python title="tuney/versions.py"
    def roll_back(self) -> str:
        state = self.read()
        if len(state["live"]) < 2:
            raise VersionError("nothing to go back to: no other version has been live")
        bad, good = state["live"].pop(), state["live"][-1]
        check_unchanged(good, state["versions"][good])
        self.write(state, f"rolled back from {bad} to {good}")
        return good
```

It checks that the good version still exists *before* it changes anything. A roll-back that fails halfway is worse than none.

### Before you do this for real

- **Run the canary before going live, too.** We put the bad version live to show the roll back. Normally you'd point the canary at a second copy of the service first.
- **Keep the old version's files.** You can't go back to an adapter you've deleted.
- **Know which version will come back.** `back` returns to whatever was live before, good or bad. To choose one yourself, use `versions live NAME`.
- **Ten messages only catch large faults.** They are a smoke test, and don't replace the full test set.
- **Be careful with logs.** Customers' messages are personal, so our service doesn't log them.

## Self-check

1. Your merged 4-bit model gives slightly different replies from the separate adapter. Is something broken?
2. Why must the order number appear in the message, when the model is usually right about it?
3. A new version passes the canary, and complaints start an hour later. What do you do first?

<details><summary>Answers</summary>

1. Probably not. Merging rounds the weights to 4 bits again. Score both, and compare them message by message.
2. Because the check is almost free and an invented number could change the wrong customer's order.
3. Roll back. Then find out why, and add a message to the canary that would have caught it.

</details>

## Key terms

**Quantised** · **merge** · **service** · **version** · **canary** · **roll back**

## Sources

- OpenAI, *Sycophancy in GPT-4o: what happened and what we're doing about it* (29 April 2025): <https://openai.com/index/sycophancy-in-gpt-4o/>
- OpenAI, *Expanding on what we missed with sycophancy* (May 2025): <https://openai.com/index/expanding-on-sycophancy/>
- `mlx-lm`, server documentation: <https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md>
- `mlx-lm`, LoRA documentation, on merging and GGUF: <https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md>
