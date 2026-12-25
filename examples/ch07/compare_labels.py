"""Our labels, the teacher's, and the teacher's with the doubtful ones fixed: three seeds each on the fresh test set.

Add dev to see the development set instead. RUNS=my-runs in front uses your own replies.
"""

import os
import sys
from statistics import mean

from tuney.data import DATA, load_set
from tuney.grade import correct, paired, parse_reply, score
from tuney.grade.seeds import usually
from tuney.runs import load_run

RUNS = os.environ.get("RUNS", "runs")
ARMS = {"our labels": "v2-urgent", "teacher": "teacher", "teacher, fixed": "teacher-fixed"}
DEV = sys.argv[1:] == ["dev"]
fresh = load_set("dev" if DEV else "final2")
danger = set((DATA / "final2-danger.txt").read_text().split())


def saved(name: str, seed: int) -> str:
    start = "ch07-fresh-" if not DEV else "ch05-" if name == "v2-urgent" else "ch07-"
    return f"{RUNS}/{start}{name}-s{seed}.jsonl"


replies = {arm: [load_run(saved(name, seed))[1] for seed in range(3)] for arm, name in ARMS.items()}


def said_urgent(rs) -> dict[str, bool]:
    return {r.id: (parse_reply(r.text).label or {}).get("urgency") == "high" for r in rs}


def cell(values: list[int]) -> str:
    return f"{mean(values):.1f} ({min(values)}-{max(values)})"


def p(value: float) -> str:
    return "p < 0.0001" if value < 0.0001 else f"p = {value:.4f}"


urgent = [e for e in fresh if e.urgency == "high"]
print("average of three seeds (lowest-highest)")
print(f"{'':15} {'all three':>15} {'intent':>15} {'urgent caught':>15} {'' if DEV else 'danger caught':>15} {'false alarms':>15}")
print(f"{'out of':15} {len(fresh):>15} {len(fresh):>15} {len(urgent):>15} {'' if DEV else len(danger):>15} {len(fresh) - len(urgent):>15}")
for arm, runs in replies.items():
    scores = [score(fresh, r) for r in runs]
    high = [said_urgent(r) for r in runs]
    print(f"{arm:15} {cell([s.all_three for s in scores]):>15} {cell([s.intent for s in scores]):>15} "
          f"{cell([s.urgent_caught for s in scores]):>15} {'' if DEV else cell([sum(h[i] for i in danger) for h in high]):>15} "
          f"{cell([s.false_alarms for s in scores]):>15}")

print("\nmessage by message, right in at least two of three seeds")
arms = list(ARMS)
for a, b in ((arms[0], arms[1]), (arms[0], arms[2]), (arms[2], arms[1])):
    whole = paired(usually([correct(fresh, r) for r in replies[a]]), usually([correct(fresh, r) for r in replies[b]]))
    caught = [usually([[said_urgent(r)[e.id] for e in urgent] for r in replies[x]]) for x in (a, b)]
    high = paired(*caught)
    print(f"  {a} against {b}: all three {whole.only_a} to {whole.only_b} ({p(whole.p)}), "
          f"urgent caught {high.only_a} to {high.only_b} ({p(high.p)})")
