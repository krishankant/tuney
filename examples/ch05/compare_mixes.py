"""Nine runs, three mixes: averages over the seeds, and the choice our rule makes.

Add 300 to compare the runs that stopped at 300 steps. RUNS=my-runs in front uses your own replies.
"""

import os
import sys
from statistics import mean

from tuney.data import load_set
from tuney.grade import by_intent, correct, paired, parse_reply, score
from tuney.grade.seeds import choose, usually
from tuney.runs import load_run

LENGTH = "-300" if sys.argv[1:] == ["300"] else ""
RUNS = os.environ.get("RUNS", "runs")
MIXES = ("v1", "v2-same", "v2-urgent")
dev = load_set("dev")
replies = {m: [load_run(f"{RUNS}/ch05-{m}{LENGTH}-s{seed}.jsonl")[1] for seed in range(3)] for m in MIXES}
scores = {m: [score(dev, r) for r in rs] for m, rs in replies.items()}


def cell(values: list[int]) -> str:
    return f"{mean(values):.1f} ({min(values)}-{max(values)})"


print("average of three seeds (lowest-highest)")
print(f"{'':10} {'all three':>15} {'urgent caught':>15} {'false alarms':>15} {'cancellations':>15}")
print(f"{'out of':10} {len(dev):>15} {scores['v1'][0].urgent_total:>15} "
      f"{len(dev) - scores['v1'][0].urgent_total:>15} {sum(e.intent == 'cancel_order' for e in dev):>15}")
for m in MIXES:
    cancels = [by_intent(dev, r)["cancel_order"].intent for r in replies[m]]
    print(f"{m:10} {cell([s.all_three for s in scores[m]]):>15} {cell([s.urgent_caught for s in scores[m]]):>15} "
          f"{cell([s.false_alarms for s in scores[m]]):>15} {cell(cancels):>15}")

urgent = [e.urgency == "high" for e in dev]


def caught(rs) -> list[bool]:
    by_id = {r.id: (parse_reply(r.text).label or {}).get("urgency") == "high" for r in rs}
    return [by_id[e.id] for e, u in zip(dev, urgent) if u]


def p(value: float) -> str:
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


print("\nmessage by message, right in at least two of three seeds")
for a, b in (("v1", "v2-same"), ("v2-same", "v2-urgent"), ("v1", "v2-urgent")):
    whole = paired(usually([correct(dev, r) for r in replies[a]]), usually([correct(dev, r) for r in replies[b]]))
    high = paired(usually([caught(r) for r in replies[a]]), usually([caught(r) for r in replies[b]]))
    print(f"  {a} against {b}: all three {whole.only_a} to {whole.only_b} ({p(whole.p)}), "
          f"urgent caught {high.only_a} to {high.only_b} ({p(high.p)})")

if not LENGTH:
    mix, seed, fixed = choose(scores, urgent_needed=18)
    print("\nurgency fixed (18 or more caught on average):", ", ".join(f"{m} {'yes' if ok else 'no'}" for m, ok in fixed.items()))
    print(f"our rule picks: {mix}, seed {seed}")
