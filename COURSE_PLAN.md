# tuney: course plan

**[← Repository home](README.md)**

Kestrel Outfitters, an invented outdoor shop, needs each support message turned into a small record software can route. You start with a prompt, measure where it fails, then train a 0.6B model to do the job and find out what the training got wrong.

## The chapters

| # | Chapter | Status |
| --- | --- | --- |
| 00 | [Prompt, RAG or fine-tune?](concepts/00-prompt-rag-or-fine-tune.md) | ready |
| 01 | [Baseline first](concepts/01-baseline-first.md) | ready |
| 02 | [Training data](concepts/02-training-data.md) | ready |
| 03 | [How training works](concepts/03-how-training-works.md) | ready |
| 04 | [LoRA and QLoRA](concepts/04-lora-and-qlora.md) | ready |
| 05 | [Did it work?](concepts/05-did-it-work.md) | ready |
| 06 | [What did it break?](concepts/06-what-did-it-break.md) | ready |
| 07 | [Learning from a bigger model](concepts/07-learning-from-a-bigger-model.md) | ready |
| 08 | [Compress, serve, roll back](concepts/08-compress-serve-roll-back.md) | ready |
| 09 | [Capstone: was it worth it?](concepts/09-was-it-worth-it.md) | ready |

## Setup

You need [uv](https://docs.astral.sh/uv/). Everything except running a model works on any computer:

```bash
uv sync
uv run tuney score runs/ch01-*.jsonl  # recompute chapter 01's scores from the saved replies
```

To run the models yourself you need an Apple Silicon Mac (`uv sync --extra mlx`), and [Ollama](https://ollama.com) with `ollama pull llama3.2:3b`.
