# tuney Plan 1 (Part 1: before you train, chapters 00–02) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the data, the grader and the model runner, measure the untuned models, and write chapters 00–02. No training happens in this plan.

**Architecture:** Labelled messages live in JSONL files and are read through one loader. `tuney eval` asks a model about each message and saves the raw replies. Scoring is a separate step that reads those saved replies, so anyone can recompute a score without a model.

**Tech Stack:** Python ≥3.12 (uv), pytest, httpx (Ollama). `mlx-lm==0.32.2` is an optional extra, needed only to run the 0.6B model.

**Spec:** `docs/superpowers/specs/2026-12-24-tuney-course-design.md`

**Later plans:** Plan 2 is chapters 03–06; Plan 3 is chapters 07–09 and the site.

## Global Constraints

- **Offline tests:** `uv run pytest` needs no network, no Ollama and no `mlx-lm`. Tests that use a real model are marked `live` and deselected by default.
- **Models:** `mlx-community/Qwen3-0.6B-4bit` through MLX and `llama3.2:3b` through Ollama, both at temperature 0. One model runs at a time, never in parallel (8 GB Mac).
- **Dependencies** are declared in the task that first imports them. None is declared unused.
- **Labels:** `intent` is one of `order_status`, `return_request`, `damaged_item`, `wrong_item`, `product_question`, `cancel_order`. `order_id` is a string of digits or `null`. `urgency` is `high` or `normal`.
- **The final test set is sealed.** No chapter in this plan scores it, and nobody reads model replies to it.
- **Nothing is overwritten:** run files are append-only, and no code deletes files.
- **Chapters** follow the spec's format. Every link returns 200, every quote appears in its source, and unmeasured numbers are marked *illustrative*.
- **Shown output is real,** and is re-run at the chapter's own commit. A difference is explained before the text uses it.
- **Git:** work is committed to `main` in this new repo, with tags `ch00`–`ch02`. Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`. Test and commit are separate commands, and tests are never piped. Nothing is pushed.

## Review Focus

1. **A cut-off reply looks like a wrong answer.** This made the trial's first baseline 0/48. Cut-off replies are counted and shown beside every score. (Tasks 2, 3)
2. **A good-looking score comes from one constant answer.** Every score is shown beside "always give the commonest answer", with urgent messages caught and false alarms. (Task 2)
3. **Odd model replies:** code fences, extra keys, text around the JSON, `1042` as a number, `"High"`, a list, an empty reply, nested braces. None crashes the grader, and each has a stated score. (Task 2)
4. **An interrupted run or review** resumes without repeating or losing messages. Resuming with a different model, prompt or data file is refused. (Tasks 3, 4)
5. **Leaks between sets,** including copies that differ only by order number or punctuation. Every shipped file is checked, not only the training file. (Tasks 1, 4)

---

### Task 1: Project, data and checks

**Files:**
- Create: `pyproject.toml`, `README.md`, `COURSE_PLAN.md`, `tuney/__init__.py`, `tuney/cli.py`, `tuney/data/__init__.py`, `tuney/data/check.py`, `data/LABELLING.md`, `data/train-v1.jsonl`, `data/valid.jsonl`, `data/dev.jsonl`
- Copy from teamy: `tools/check_listings.py`, `tools/verify.py`
- Test: `tests/test_data.py`

**Interfaces (produces):**
- `Example(id: str, message: str, intent: str, order_id: str | None, urgency: str)`, a frozen dataclass; `.label -> dict`
- `load(path) -> list[Example]`, raising `DataError` with file and line number
- `similarity(a: str, b: str) -> float`: overlap of 3-letter groups after lowercasing, removing punctuation and replacing digits with `#`
- `leaks(sets: dict[str, list[Example]], limit: float = 0.6) -> list[Leak]`, across sets only
- `balance(examples) -> dict`: counts by intent, urgency, and missing order id
- `tuney data check`: prints both reports and exits 1 on any leak or bad label

- [ ] **Step 1: Commit the existing work** (`trial/`, `docs/`, `.gitignore`) as the first commit.
- [ ] **Step 2: Write `data/LABELLING.md`.** Label what the customer wants us to do. `high` means the message names a time in the next few days by which they need something, or a safety risk. Time already waited isn't urgent. An exchange is a `return_request`. Prices, sizes and quantities are never order ids. Each rule gets two examples.
- [ ] **Step 3: Write the failing tests**

```python
def test_copy_with_new_order_number_is_a_leak():
    assert similarity("Please cancel order 1083.", "please cancel order 4477") >= 0.95

def test_different_messages_about_the_same_thing_are_not_a_leak():
    assert similarity("Please cancel order 1083.", "Cancel the pre-order 4265.") < 0.6

@pytest.mark.parametrize("bad", [{"urgency": "High"}, {"intent": "refund"}, {"order_id": 1042},
                                 {"order_id": ""}, {"message": "  "}])
def test_bad_label_is_refused_with_its_line_number(tmp_path, bad): ...  # DataError matching r":1:"

def test_every_shipped_file_loads_and_no_message_crosses_sets(): ...    # globs data/*.jsonl
def test_order_id_appears_in_its_message(): ...                         # every shipped file
def test_trial_files_converted_without_change(): ...                    # 102, 12, and the first 48 of dev
```

- [ ] **Step 4: Run `uv run pytest tests/test_data.py`.** Expected: FAIL, `No module named 'tuney.data'`.
- [ ] **Step 5: Implement, and convert the trial's `raw/*.txt`.** Ids are `t1-001`, `v-01` and `dev-001` onwards.
- [ ] **Step 6: Run `uv run pytest`, then `uv run tuney data check`.** Expected: all pass; the report shows 20 of 102 training messages urgent and no leaks.
- [ ] **Step 7: Commit.**

### Task 2: The grader

**Files:** Create `tuney/grade/__init__.py`, `tuney/grade/parse.py`, `tuney/grade/score.py`, `tuney/grade/stats.py`. Test: `tests/test_grade.py`

**Interfaces**
- Consumes: `Example`
- Produces:
  - `parse_reply(text: str) -> Parsed(label: dict | None, clean: bool)`. `clean` means the reply was exactly one JSON object with the three keys.
  - `Reply(id, text, finish, seconds)`, where `finish` is `"stop"` or `"length"`
  - `score(examples, replies) -> Score(n, all_three, intent, order_id, urgency, urgent_caught, urgent_total, false_alarms, clean, cut_off, confusion)`
  - `constant_baseline(examples) -> Score`: the commonest value of each field
  - `wilson(k, n) -> tuple[float, float]` and `paired(a_ok, b_ok) -> Paired(only_a, only_b, p)`, using the exact test

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("text,order_id,clean", [
    ('{"intent":"cancel_order","order_id":"1042","urgency":"high"}', "1042", True),
    ('```json\n{"intent":"cancel_order","order_id":"1042","urgency":"high"}\n```', "1042", False),
    ('Sure! {"intent":"cancel_order","order_id":1042,"urgency":"high","note":{"a":1}}', "1042", False),
])
def test_usable_replies_are_read(text, order_id, clean): ...

@pytest.mark.parametrize("text", ["", "[]", "null", '"high"', '{"intent": "cancel', "I can't help"])
def test_unusable_replies_score_zero_and_never_raise(text): assert parse_reply(text).label is None

def test_wrong_case_is_wrong(): ...            # "High" does not match "high"
def test_missing_or_extra_reply_is_refused(): ...   # ValueError naming the id
def test_always_normal_shows_zero_urgent_caught(): ...
def test_cut_off_replies_are_counted(): ...
def test_trial_scores_are_reproduced(): ...
    # from trial/out-*.json, (all_three, urgent_caught): base-plain300 (8, 8), base-few (8, 8),
    # tuned (29, 0), llama3b-plain (19, 10), llama3b-few (25, 10); tuned vs llama3b-few p == 0.5413
```

- [ ] **Step 2: Run them.** Expected: FAIL on import.
- [ ] **Step 3: Implement.** Find the object with `json.JSONDecoder().raw_decode` from the first `{`, so nested braces work.
- [ ] **Step 4: Run `uv run pytest`.** Expected: PASS. If a trial score differs, find out why before going on.
- [ ] **Step 5: Commit.**

### Task 3: Models and the runner

**Files:** Create `tuney/prompt.py`, `tuney/models/__init__.py`, `tuney/models/fake.py`, `tuney/models/mlx.py`, `tuney/models/ollama.py`, `tuney/runs.py`; modify `tuney/cli.py`, `pyproject.toml` (httpx; extra `mlx`). Test: `tests/test_models.py`, `tests/test_runs.py`

**Interfaces**
- Consumes: `load`, `Reply`, `score`, `constant_baseline`, `paired`
- Produces:
  - `messages(text, shots: list[Example]) -> list[dict]`, with the trial's instructions unchanged
  - `fixed_shots() -> list[Example]`: the trial's six, from `train-v1` only
  - `Model.reply(messages, max_tokens) -> tuple[str, str]` (text, finish), implemented by `FakeModel`, `MlxModel(model, adapter=None)` and `OllamaModel(model)`; `ModelUnavailable`
  - `run(model, examples, shots, path, max_tokens=300)`: writes a header line (model, adapter, shots, prompt hash, data hash, `max_tokens`), then one line per reply as it arrives
  - `tuney ask TEXT`; `tuney eval --model --shots zero|few --set dev --out NAME`; `tuney score FILE…`; `tuney compare A B`

- [ ] **Step 1: Write the failing tests**

```python
def test_interrupted_run_resumes_without_repeating(tmp_path): ...  # FakeModel raises at item 3; second run asks only 3..n
def test_half_written_last_line_is_asked_again(tmp_path): ...
def test_resume_with_other_settings_is_refused(tmp_path): ...      # message names the field that differs
def test_final_set_is_refused_without_the_final_flag(): ...        # exit 2: "sealed"
def test_ollama_length_becomes_cut_off(): ...                      # httpx.MockTransport, done_reason "length"
def test_ollama_not_running_is_one_clear_line(): ...               # exit 1, no traceback, run stops at once
def test_missing_mlx_says_how_to_install(monkeypatch): ...         # "uv sync --extra mlx"
def test_shots_never_come_from_dev(): ...
```

- [ ] **Step 2: Run them.** Expected: FAIL on import.
- [ ] **Step 3: Implement.** `MlxModel` uses `mlx_lm.stream_generate` and its `finish_reason`, with `enable_thinking=False`. Import `mlx_lm` only inside `MlxModel`.
- [ ] **Step 4: Run `uv run pytest`.** Expected: PASS without the `mlx` extra installed.
- [ ] **Step 5: Live check.** Install the extra. Run `tuney ask "Order 1042 came torn, I leave Friday"` on each model, one after the other. Expected: a reply and its parsed label from both.
- [ ] **Step 6: Commit.**

### Task 4: New messages and the label review

**Files:** Create `data/final.jsonl`, `tuney/data/review.py`; modify `data/dev.jsonl`, `tuney/cli.py`. Test: `tests/test_review.py`, `tests/test_data.py`

**Interfaces (produces):**
- `tuney data review final`: shows one message at a time with its proposed label. Enter accepts; `i`, `o` or `u` changes a field; `s` skips; `q` quits. Decisions are appended to `data/final.review.jsonl`, and the data file isn't edited.
- `apply_review(examples, decisions) -> list[Example]`
- `review_status(path) -> Status(checked, changed, skipped, total)`

- [ ] **Step 1: Write the messages, before looking at any baseline result.** 50 for dev (`dev-049` to `dev-098`) and 150 for final (25 per intent, at least 45 urgent, about 40% with no order id). Vary length, tone, spelling and where the number appears. Include messages with misleading numbers and with two possible intents.
- [ ] **Step 2: Add the failing tests:** the final set's counts match Step 1; quitting and restarting resumes at the next unchecked message; an invalid value is asked for again; Ctrl-C loses nothing; the last decision for an id wins.
- [ ] **Step 3: Implement, then run `uv run pytest` and `uv run tuney data check`.** Expected: PASS, with no leaks across the four files.
- [ ] **Step 4: Commit.**

### Task 5: Chapter 00, prompt, RAG or fine-tune?

**Files:** Create `concepts/00-prompt-rag-or-fine-tune.md`, `examples/ch00/three_problems.py`, `docs/kestrel/returns.md` (copied from teamy); modify `COURSE_PLAN.md`, `README.md`

- [ ] **Step 1: Write the example.** Three problems on the 0.6B model: a reply's tone (change the prompt); the returns window (wrong or invented without the page, then asked again with it); and sorting messages (a stable, narrow, repeated job, so a candidate for tuning).
- [ ] **Step 2: Run it and read the replies.** If a reply doesn't show what was expected, the chapter reports what happened.
- [ ] **Step 3: Write the chapter,** with a decision diagram, a "when not to fine-tune" list, and arXiv 2405.05904 as the source on teaching new facts.
- [ ] **Step 4: Run `tools/verify.py` on the chapter.** Expected: `0 problems`.
- [ ] **Step 5: Commit, tag `ch00`, then run `tools/check_listings.py`.** Expected: `OK`.

### Task 6: Chapter 01, baseline first

**Files:** Create `concepts/01-baseline-first.md`, `examples/ch01/baseline.sh`, `runs/ch01-*.jsonl`; modify `COURSE_PLAN.md`

- [ ] **Step 1: Run the four baselines on dev (98 messages), one at a time:** each model with `zero` and with `few`. Then run the 0.6B `zero` setup again with `--max-tokens 80`, to show the cut-off mistake.
- [ ] **Step 2: Recompute every score from the saved files,** and compare with what the runs printed. Expected: identical.
- [ ] **Step 3: Read every wrong reply from the best setup,** and at least 15 from each of the others. Group the errors by cause.
- [ ] **Step 4: Write the chapter.** Show the constant-answer baseline, uncertainty, urgent messages caught and false alarms. Work one paired comparison through by hand. State which setup is the one to beat, chosen by all-three score with urgent caught shown beside it; if the top two can't be separated, say so and carry both forward.
- [ ] **Step 5: Verify, commit, tag `ch01`, check listings.**

### Task 7: Chapter 02, training data

**Files:** Create `concepts/02-training-data.md`, `tuney/data/copycat.py`, `examples/ch02/leak.py`; modify `COURSE_PLAN.md`. Test: `tests/test_copycat.py`

**Interfaces (produces):** `Copycat(examples).label(message) -> dict`. It copies the label of the most similar training message and learns nothing, so it shows a leak clearly without any training.

- [ ] **Step 1: Write the failing tests:** an exact copy returns its own label; ties go to the earlier example; the order id is taken from the new message, not the copied one; an empty training set raises `ValueError`.
- [ ] **Step 2: Implement, and run `uv run pytest`.** Expected: PASS.
- [ ] **Step 3: Write and run `leak.py`.** Score Copycat on dev; add 20 dev messages with changed order numbers to its examples; score again, separately for the 20 leaked and 78 untouched messages. Then run the leak check on the same data. Expected: the check reports all 20. The scores are whatever they are.
- [ ] **Step 4: Write the chapter:** labelling rules, balance (20 of 102 urgent), splits, the leak, and what `train-v1` is likely to teach badly. LIMA (arXiv 2305.11206) is the source on small, careful datasets. The urgency result from the trial isn't revealed; chapter 05 does that.
- [ ] **Step 5: Verify, commit, tag `ch02`, check listings.**

### Task 8: Final check and the user's label review

- [ ] **Step 1: In a clean clone, run `uv sync`, `uv run pytest`, `uv run tuney data check`, and `uv run tuney score runs/*.jsonl`.** Expected: all pass without `mlx` or Ollama, and the scores match chapter 01.
- [ ] **Step 2: Whole-branch review.** Fix Critical and Important findings, each with a test that failed first.
- [ ] **Step 3: Pause.** The user runs `uv run tuney data review final`. Plan 2 starts after all 150 are checked, and reports how many labels changed.
