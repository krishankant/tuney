"""Compare training mixes over several seeds. The rules were written down before any run was made."""

from __future__ import annotations

from statistics import mean

from .score import Score


def middle_seed(scores: list[Score]) -> int:
    """The seed with the middle score. Taking the best one would be taking the luckiest one."""
    order = sorted(range(len(scores)), key=lambda i: (scores[i].all_three, i))
    middle = scores[order[len(order) // 2]].all_three
    return min(i for i, s in enumerate(scores) if s.all_three == middle)


def choose(runs: dict[str, list[Score]], urgent_needed: int) -> tuple[str, int, dict[str, bool]]:
    """(mix, seed, which mixes are fixed). Fixed: catches enough urgent messages on average."""
    fixed = {mix: mean(s.urgent_caught for s in scores) >= urgent_needed for mix, scores in runs.items()}
    able = [mix for mix in runs if fixed[mix]] or list(runs)
    best = max(able, key=lambda mix: mean(s.all_three for s in runs[mix]))
    return best, middle_seed(runs[best]), fixed


def usually(oks: list[list[bool]]) -> list[bool]:
    """For each message: did more than half of the seeds get it right?"""
    return [sum(row) * 2 > len(row) for row in zip(*oks, strict=True)]
