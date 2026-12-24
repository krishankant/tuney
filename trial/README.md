# Trial run (24 Dec 2026)

A throwaway test of whether the course demo works on an 8 GB M2 Mac. Kept as a record; the course's lab is built separately.

**Task:** turn a support message into JSON with `intent`, `order_id` and `urgency`. 102 training, 12 validation and 48 test messages, all written and labelled by Claude.

| Setup | Fully correct | Urgent caught | Seconds per message |
| --- | --- | --- | --- |
| Qwen3-0.6B 4-bit, plain prompt | 8/48 | 8/11 | 0.84 |
| Qwen3-0.6B 4-bit, examples in prompt | 8/48 | 8/11 | 0.42 |
| Qwen3-0.6B 4-bit, tuned | 29/48 | 0/11 | 0.27 |
| llama3.2:3b, plain prompt | 19/48 | 10/11 | 1.13 |
| llama3.2:3b, examples in prompt | 25/48 | 10/11 | 0.64 |

Training: 300 steps, batch 1, 8 layers, rank 8, learning rate 1e-4; 102 s; 5.5 MB adapter.

**Read with care:**
- The tuned model always answers "normal" urgency.
- Tuned against the 3B model with examples: 29 to 25 could be chance (exact p = 0.54).
- `out-base-plain.json` is an unfair first run: an 80-token limit cut its answers off. `out-base-plain300.json` replaces it.
- These test messages have now been studied, so the course must not use them as its final test set.

```bash
python3 score.py          # recompute the scores from the saved replies
uv sync                   # about 600 MB, needed only to run the models
uv run python run.py tuned mlx mlx-community/Qwen3-0.6B-4bit zero adapters   # overwrites out-tuned.json
```
