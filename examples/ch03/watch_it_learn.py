"""Train the tiny word model three ways: a good learning rate, one that's too high, and for too long."""

from tuney.data import load_set
from tuney.tiny.words import WordModel, loss, train

TRAIN, DEV = load_set("train-v1"), load_set("dev")
URGENT = [e for e in DEV if e.urgency == "high"]


def show(title: str, rate: float, stops: list[int]) -> WordModel:
    model, done = WordModel(TRAIN), 0
    print(f"\n{title} (learning rate {rate})")
    print(" step  training loss  dev loss  urgent caught")
    for stop in stops:
        train(model, TRAIN, rate, stop - done)
        done = stop
        caught = sum(model.chance(e.message) > 0.5 for e in URGENT)
        print(f"{stop:>5} {loss(model, TRAIN):>14.3f} {loss(model, DEV):>9.3f} {f'{caught}/{len(URGENT)}':>14}")
    return model


model = show("A good rate", 1.0, [0, 1, 2, 5, 10, 30, 100, 200])
print(f"\n{len(model.weights)} weights. The highest and lowest:")
ranked = sorted(model.index, key=model.weight)
print("  urgent:", ", ".join(f"{w} {model.weight(w):+.2f}" for w in ranked[:-7:-1]))
print("  normal:", ", ".join(f"{w} {model.weight(w):+.2f}" for w in ranked[:6]))
show("Too high", 30.0, [0, 1, 2, 3, 4, 5, 10])
show("Too long", 1.0, [200, 1000, 3000, 10000, 30000])
