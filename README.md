# tuney

A course on **fine-tuning small language models**: can a tiny model, trained on our own examples, do one narrow job as well as a larger one, and is it worth it?

**Start here: [the course plan](COURSE_PLAN.md).**

```bash
uv sync                    # the lab, without any model
uv run pytest              # tests: no network, no model
uv run tuney data check    # the labelled messages: balance, and leaks between sets
```
