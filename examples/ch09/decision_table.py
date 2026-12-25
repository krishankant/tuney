"""Every option side by side on the fresh test set, including the tuned model with a word check for danger.

RUNS=my-runs in front uses your own replies.
"""

import json
import os
from dataclasses import replace
from statistics import median

from tuney.danger import sounds_dangerous
from tuney.data import DATA, load_set
from tuney.grade import constant_baseline, correct, paired, parse_reply, score, wilson
from tuney.runs import load_run

RUNS = os.environ.get("RUNS", "runs")
fresh = load_set("final2")
danger = set((DATA / "final2-danger.txt").read_text().split())
text = {e.id: e.message for e in fresh}


def with_word_check(replies):
    """The same replies, but a message that sounds dangerous is always marked urgent."""
    out = []
    for r in replies:
        label = parse_reply(r.text).label
        out.append(replace(r, text=json.dumps({**label, "urgency": "high"})) if label and sounds_dangerous(text[r.id]) else r)
    return out


def with_urgency_from(replies, others):
    """The first model's intent and order number, the second one's urgency, and the time of both."""
    other = {r.id: r for r in others}
    out = []
    for r in replies:
        label, o = parse_reply(r.text).label, other[r.id]
        urgency = (parse_reply(o.text).label or {}).get("urgency")
        out.append(replace(r, text=json.dumps({**(label or {}), "urgency": urgency}), seconds=r.seconds + o.seconds))
    return out


def row(name, s, replies=None):
    lo, hi = wilson(s.all_three, s.n)
    high = {r.id for r in replies or [] if (parse_reply(r.text).label or {}).get("urgency") == "high"}
    speed = f"{median(r.seconds for r in replies):.2f}" if replies else ""
    print(f"{name:26} {s.all_three:>9} {f'{lo:.0%}-{hi:.0%}':>10} {f'{s.urgent_caught}/{s.urgent_total}':>8} "
          f"{f'{len(high & danger)}/{len(danger)}':>8} {s.false_alarms:>7} {speed:>7}")


print(f"{'':26} {'all three':>9} {'95% range':>10} {'urgent':>8} {'danger':>8} {'false':>7} {'sec per':>7}")
print(f"{'':26} {'right':>9} {'':>10} {'caught':>8} {'caught':>8} {'alarms':>7} {'message':>7}")
row("always the same answer", constant_baseline(fresh))
runs = {"small, untuned": "small-zero", "3B with examples": "big-few", "tuned (chosen)": "v2-urgent-s1"}
saved = {name: load_run(f"{RUNS}/ch07-fresh-{file}.jsonl")[1] for name, file in runs.items()}
saved["tuned + word check"] = with_word_check(saved["tuned (chosen)"])
saved["tuned, 3B for urgency"] = with_urgency_from(saved["tuned (chosen)"], saved["3B with examples"])
for name, replies in saved.items():
    row(name, score(fresh, replies), replies)

heard = {e.id for e in fresh if sounds_dangerous(e.message)}
print(f"\nword check alone: {len(heard & danger)} of {len(danger)} dangers heard, "
      f"{sum(e.id in heard and e.urgency == 'normal' for e in fresh)} ordinary messages flagged")
print("dangers missed by both:")
urgent = {r.id for r in saved["tuned + word check"] if (parse_reply(r.text).label or {}).get("urgency") == "high"}
for i in sorted(danger - urgent):
    print(f"  {text[i]}")
plain = [e for e in fresh if e.id not in danger]
print(f"\nall three right, danger messages apart from the {len(plain)} others:")
others = []
for name in ("3B with examples", "tuned (chosen)"):
    good = dict(zip([e.id for e in fresh], correct(fresh, saved[name])))
    others.append([good[e.id] for e in plain])
    print(f"  {name:18} danger {sum(good[i] for i in danger)}/{len(danger)}, others {sum(good[e.id] for e in plain)}/{len(plain)}")
print(f"  on the {len(plain)} others: {paired(*others).only_b} to {paired(*others).only_a}, p = {paired(*others).p:.4f}")
print()
for a, b in (("tuned (chosen)", "3B with examples"), ("tuned + word check", "3B with examples")):
    r = paired(correct(fresh, saved[a]), correct(fresh, saved[b]))
    print(f"{a} against {b}: {r.only_a} to {r.only_b}, p = {r.p:.4f}")
