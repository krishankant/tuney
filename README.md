# tuney

A course on **fine-tuning small language models**: can a tiny model, trained on our own examples, do one narrow job as well as a larger one, and is it worth it?

**Start here: [the course plan](COURSE_PLAN.md)**, or read it as a website: <https://krishankant.github.io/tuney/>.

```bash
uv sync                    # the lab, without any model
uv run pytest              # tests: no network, no model
uv run tuney data check    # the labelled messages: balance, and leaks between sets
```

| Command | What it does | Chapter |
| --- | --- | --- |
| `uv run tuney ask "…"` | label one message; `--model small\|big`, `--shots few` | 01 |
| `uv run tuney eval --model small --out NAME` | label the dev set, saving every raw reply; carries on if interrupted | 01 |
| `uv run tuney score FILE…` | score saved replies, without a model; `--confusion` | 01 |
| `uv run tuney compare A B` | is one run really better than another? | 01 |
| `uv run tuney train NAME` | train an adapter and record what went into it; `--data`, `--steps`, `--seed` | 04 |
| `uv run tuney score --by-intent FILE…` | the same scores, for each kind of message | 05 |
| `uv run tuney probe --out NAME` | ask 40 questions outside the job; `tuney probe-score` scores them | 06 |
| `uv run tuney teach --runs DIR` | have a bigger model label the training messages; `tuney teach-report` checks its work | 07 |
| `uv run tuney merge` | merge an adapter into its model | 08 |
| `uv run tuney versions` | name versions, make one live, go back | 08 |
| `uv run tuney serve` | run the live version as a local service; `tuney canary` checks it | 08 |
| `uv run tuney data check` | balance, and leaks between sets | 02 |
| `uv run tuney data review final` | check the proposed labels, one message at a time; `--id` to look at one again | 02 |

The first trial of the idea is kept in [`trial/`](trial/README.md) (it gives away what chapter 05 finds). Status: all ten chapters are ready.
