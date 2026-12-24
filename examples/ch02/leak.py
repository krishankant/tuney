"""What a leak does to a score. Copycat learns nothing, so any gain here is fake.

Run: uv run python examples/ch02/leak.py
"""

import re
from dataclasses import replace

from tuney.data import load_set
from tuney.data.check import leaks
from tuney.data.copycat import Copycat
from tuney.grade import score

train, dev = load_set("train-v1"), load_set("dev")

# Twenty dev messages slip into the training file, disguised with a new order number.
leaked = dev[::5]
copies = [replace(e, id=f"copy-{e.id}", message=re.sub(r"\b\d{4}\b", "9999", e.message),
                  order_id="9999" if e.order_id else None) for e in leaked]
leaked_ids = {e.id for e in leaked}
untouched = [e for e in dev if e.id not in leaked_ids]


def show(name, examples, copycat):
    s = score(examples, copycat.replies(examples))
    print(f"{name:34} {s.all_three:>3}/{s.n:<3} {s.all_three / s.n:.0%}")


clean, dirty = Copycat(train), Copycat(train + copies)
print("fully right")
show("clean training data, all of dev", dev, clean)
show("with the leak, all of dev", dev, dirty)
show("  only the leaked messages, before", leaked, clean)
show("  only the leaked messages, after", leaked, dirty)
show("  only the untouched, before", untouched, clean)
show("  only the untouched, after", untouched, dirty)

found = leaks({"train": train + copies, "dev": dev})
print(f"\nleak check: {len(found)} found")
for k in found[:3]:
    print(f"  {k.similarity:.2f}  {k.a[1]}  matches  {k.b[1]}")
