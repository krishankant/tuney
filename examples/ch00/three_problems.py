"""Three Kestrel problems on the same 0.6B model: one needs a better prompt, one needs a document, one might need tuning.

Run: uv run python examples/ch00/three_problems.py
"""

from pathlib import Path

from tuney.data import load_set
from tuney.grade import parse_reply
from tuney.models import open_model
from tuney.prompt import messages

RETURNS_PAGE = (Path(__file__).parents[2] / "docs/kestrel/returns.md").read_text()
model = open_model("small")


def ask(system: str, user: str) -> str:
    text, finish = model.reply([{"role": "system", "content": system}, {"role": "user", "content": user}], 200)
    return text.strip() + (" [cut off]" if finish == "length" else "")


print("== 1. The tone is wrong")
late = "My tent is three days late. What's going on?"
print("plain prompt:  ", ask("You answer customers of Kestrel Outfitters, an outdoor shop.", late))
print("better prompt: ", ask("You answer customers of Kestrel Outfitters, an outdoor shop. Reply in at most two short, "
                             "friendly sentences: say sorry, then ask for the order number. Promise nothing.", late))

print("\n== 2. The facts are missing")
question = "How many days do I have to return a jacket, and when do the days start?"
print("no document:   ", ask("You answer customers of Kestrel Outfitters. Answer in one sentence.", question))
print("with document: ", ask("You answer customers of Kestrel Outfitters. Answer in one sentence, using only this page:\n\n"
                             + RETURNS_PAGE, question))

print("\n== 3. The same small job, thousands of times")
right = 0
examples = load_set("valid")
for e in examples:
    label = parse_reply(model.reply(messages(e.message, []), 300)[0]).label
    right += label == e.label
    if e.id in ("v-05", "v-11"):
        print(f"{e.message}\n   should be {e.label}\n   answered  {label}")
print(f"fully right: {right} of {len(examples)}")
