"""The `tuney` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import DATA, DataError, load
from .data.check import balance, leaks


def data_files(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.glob("*.jsonl")) if not p.name.endswith(".review.jsonl")}


def data_check(args) -> int:
    sets = {name: load(p) for name, p in data_files(Path(args.dir)).items()}
    if not sets:
        print(f"no data files in {args.dir}")
        return 1
    for name, examples in sets.items():
        b = balance(examples)
        print(f"{name}: {b['n']} messages, {b['urgency'].get('high', 0)} urgent, {b['no_order_id']} without an order id")
        print("   " + ", ".join(f"{k} {v}" for k, v in sorted(b["intent"].items())))
    found = leaks(sets)
    for k in found:
        print(f"LEAK {k.similarity:.2f}: {k.a[0]}/{k.a[1]} and {k.b[0]}/{k.b[1]}")
    print(f"{len(found)} leaks between sets")
    return 1 if found else 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tuney", description="The lab for the tuney course.")
    sub = p.add_subparsers(required=True, metavar="command")
    data = sub.add_parser("data", help="look after the labelled messages").add_subparsers(required=True, metavar="action")
    check = data.add_parser("check", help="balance, and leaks between sets")
    check.add_argument("--dir", default=str(DATA))
    check.set_defaults(run=data_check)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except DataError as e:
        print(e, file=sys.stderr)
        return 1
