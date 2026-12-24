"""Which urgent messages do the tuned models miss: the ones with a date, or the ones that only describe a danger?"""

import os
from collections import Counter

from tuney.data import load_set
from tuney.grade import parse_reply
from tuney.runs import load_run

RUNS = os.environ.get("RUNS", "runs")
# Urgent messages that name no day or time, sorted by hand: the danger is the only clue.
DANGER = {"dev": ("dev-019", "dev-021", "dev-066", "dev-073"),
          "final": ("final-018", "final-055", "final-056", "final-065", "final-071", "final-115", "final-126", "final-129")}


def missed(path: str, urgent) -> set[str]:
    said = {r.id: (parse_reply(r.text).label or {}).get("urgency") for r in load_run(path)[1]}
    return {e.id for e in urgent if said[e.id] != "high"}


def show(title: str, name: str, paths: list[str]) -> None:
    urgent = [e for e in load_set(name) if e.urgency == "high"]
    misses = [missed(p, urgent) for p in paths]
    for kind, ids in (("danger only", set(DANGER[name])), ("day or time", {e.id for e in urgent} - set(DANGER[name]))):
        print(f"{title:22} {kind}: missed {sum(len(m & ids) for m in misses)} of {len(ids) * len(paths)}")
    if len(paths) > 1:
        texts = {e.id: e.message for e in urgent}
        for i, n in Counter(i for m in misses for i in m).most_common(3):
            print(f"    missed by {n} of {len(paths)}: {texts[i]}")


show("dev, nine tuned models", "dev", [f"{RUNS}/ch05-{m}-s{s}.jsonl" for m in ("v1", "v2-same", "v2-urgent") for s in range(3)])
show("final, tuned", "final", [f"{RUNS}/ch05-final-tuned.jsonl"])
show("final, 3B", "final", [f"{RUNS}/ch05-final-big-few.jsonl"])
