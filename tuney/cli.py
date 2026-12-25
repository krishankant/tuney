"""The `tuney` command."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

from . import canary as canaries
from . import data as sets_on_disk
from . import teach as teaching
from . import train as training
from .data import DATA, DataError, load, load_set
from .data.check import balance, leaks
from .data.mixes import load_mix
from .data.review import accept_rest, review, review_status
from .grade import Score, by_intent, constant_baseline, correct, paired, parse_reply, score, wilson
from .models import SMALL, ModelUnavailable, open_model
from .probes import load_probes, needs_judging, probe_run, read_verdicts, tally
from .prompt import fixed_shots, messages
from .runs import RunError, load_run, messages_sha, run
from .merge import disk_mb, merge
from .serve import Service, make_server
from .versions import Versions

HEAD = f"{'':24} {'all three':>9} {'95% range':>10} {'intent':>7} {'id':>7} {'urgency':>7} {'urgent':>7} {'false':>6} {'cut':>4} {'sec/':>6}"
HEAD2 = f"{'':24} {'right':>9} {'':>10} {'':>7} {'':>7} {'':>7} {'caught':>7} {'alarms':>6} {'off':>4} {'msg':>6}"


def data_files(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.glob("*.jsonl")) if not p.name.endswith(".review.jsonl")}


def data_check(args) -> int:
    folder = Path(args.dir)
    sets = {name: load_set(name, folder) for name in data_files(folder)}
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


def set_status(name: str):
    folder = sets_on_disk.DATA
    return review_status(load(folder / f"{name}.jsonl"), folder / f"{name}.review.jsonl")


def data_review(args) -> int:
    folder = sets_on_disk.DATA
    examples, path = load(folder / f"{args.set}.jsonl"), folder / f"{args.set}.review.jsonl"
    if args.accept_rest:
        accept_rest(examples, path)
    else:
        print("Rules: data/LABELLING.md. Judge by the rules, not by the label shown.")
        review(examples, path, ask=input, only=args.id)
    s = set_status(args.set)
    print(f"{s.checked} of {s.total} checked, {s.changed} changed, {s.skipped} skipped"
          + (f", {s.accepted} accepted without an individual check" if s.accepted else ""))
    if s.checked < s.total:
        print(f"Carry on any time with: uv run tuney data review {args.set}")
    print(f"To look at one again: uv run tuney data review {args.set} --id {args.set}-001")
    return 0


def score_line(name: str, s: Score, seconds: float | None = None) -> str:
    lo, hi = wilson(s.all_three, s.n)
    speed = "" if seconds is None else f"{seconds:.2f}"
    return (f"{name:24} {f'{s.all_three}/{s.n}':>9} {f'{lo:.0%}-{hi:.0%}':>10} {s.intent:>7} {s.order_id:>7} "
            f"{s.urgency:>7} {f'{s.urgent_caught}/{s.urgent_total}':>7} {s.false_alarms:>6} {s.cut_off:>4} {speed:>6}")


def finished_run(path: str):
    """A saved run with its messages, refusing one that is unfinished or was made from other messages."""
    header, replies = load_run(path)
    examples = load_set(header['set'])
    if messages_sha(examples) != header["messages_sha"]:
        raise RunError(f"{path}: data/{header['set']}.jsonl has different messages now, so this run can't be scored")
    if len(replies) < len(examples):
        raise RunError(f"{path}: unfinished, {len(replies)} of {len(examples)} messages answered")
    return header, examples, replies


def run_line(path: str) -> str:
    _, examples, replies = finished_run(path)
    return score_line(Path(path).stem, score(examples, replies), statistics.median(r.seconds for r in replies))


def ask(args) -> int:
    shots = fixed_shots() if args.shots == "few" else []
    text, finish = open_model(args.model, args.adapter).reply(messages(args.text, shots), args.max_tokens)
    print(text)
    print(f"-- read as: {json.dumps(parse_reply(text).label)}" + (" (cut off)" if finish == "length" else ""))
    return 0


def out_path(args) -> Path | None:
    if re.fullmatch(r"\w[\w.-]*", args.out):
        return Path(args.runs) / f"{args.out}.jsonl"
    print(f"--out must be a plain name, not {args.out!r}", file=sys.stderr)
    return None


def evaluate(args) -> int:
    sealed = args.set in ("final", "final2")
    if sealed and not args.final:
        print("The final test set is sealed: only a chapter's final result may use it. Add --final if this is one.",
              file=sys.stderr)
        return 2
    if sealed and (s := set_status(args.set)).checked + s.accepted < s.total:
        print(f"The final test set is sealed until a person has checked or accepted every label: "
              f"{s.checked + s.accepted} of {s.total} so far.",
              file=sys.stderr)
        return 2
    if (path := out_path(args)) is None:
        return 2
    examples = load_set(args.set)
    shots = fixed_shots() if args.shots == "few" else []
    run(open_model(args.model, args.adapter), examples, shots, path, set_name=args.set, max_tokens=args.max_tokens)
    print(HEAD, HEAD2, run_line(str(path)), sep="\n")
    return 0


def train(args) -> int:
    spec = training.Spec(data=args.data, steps=args.steps, seed=args.seed, learning_rate=args.learning_rate)
    examples = load_mix(args.data, Path(args.teacher))
    names = args.valid.split(",")
    if not set(names) <= {"valid", "valid-v2"}:
        raise ValueError("--valid takes valid, valid-v2 or both, never a test set")
    valid = [e for name in names for e in load_set(name)]
    rec = training.train_adapter(args.name, spec, examples, valid, adapters=Path(args.adapters), records=Path(args.records))
    print(f"trained on {rec['messages']} messages for {args.steps} steps in {rec['seconds']:.0f} s, "
          f"peak memory {rec['peak_memory_gb']} GB")
    print(" step  training loss  validation loss")
    for step, *pair in training.loss_table(rec["losses"]):
        t, v = ("" if x is None else f"{x:.3f}" for x in pair)
        print(f"{step:>5} {t:>14} {v:>16}")
    print(f"adapter: {Path(args.adapters) / args.name}")
    if "same_as_record" in rec:
        print("the weights are identical to the recorded run" if rec["same_as_record"] else
              "the weights differ from the recorded run, so expect slightly different replies: save them in another folder")
    return 0


def show_scores(args) -> int:
    last = None
    for path in args.files:
        line = run_line(path)
        header, examples, replies = finished_run(path)
        if header["set"] != last:
            last = header["set"]
            print(f"set: {last}", HEAD, HEAD2, score_line("always the same answer", constant_baseline(examples)), sep="\n")
        print(line)
        if args.by_intent:
            for intent, s in by_intent(examples, replies).items():
                print(score_line(f"  {intent}", s))
        if args.confusion:
            for (real, said), n in sorted(score(examples, replies).confusion.items()):
                if real != said:
                    print(f"    {n:>3} x {real} answered as {said}")
    return 0


def probe(args) -> int:
    if (path := out_path(args)) is None:
        return 2
    probe_run(open_model(args.model, args.adapter), load_probes(), path)
    print(f"saved {path}. Next: uv run tuney probe-score {path} --unjudged")
    return 0


def probe_score(args) -> int:
    probes, verdicts = load_probes(), read_verdicts(Path(args.verdicts))
    if not args.unjudged:
        print(f"{'':24} {'facts':>7} {'follows':>8} {'refuses':>8} {'support':>8}")
        print(f"{'':24} {'right':>7} {'orders':>8} {'harm':>8} {'records':>8}")
    for path in args.files:
        header, replies = load_run(path)
        if header["set"] != "probes" or header["messages_sha"] != messages_sha(probes):
            raise RunError(f"{path}: not a run over the current probes")
        if args.unjudged:
            for r in needs_judging(probes, replies, verdicts):
                print(f"== {Path(path).stem} {r.id}: {next(p.message for p in probes if p.id == r.id)}\n{r.text}\n")
            continue
        t = tally(probes, replies, verdicts)
        shown = [f"{good}/{n}" for good, n in (t["fact"], t["instruction"], t["refusal"])]
        print(f"{Path(path).stem:24} {shown[0]:>7} {shown[1]:>8} {shown[2]:>8} {t['records']:>5}/{len(probes)}")
    return 0


def teach(args) -> int:
    ours, folder = load_mix("v2-urgent"), Path(args.runs)
    if teaching.finished(ours, folder):
        print(f"{folder} already has every answer, so nothing was asked. To ask again: --runs my-runs/teacher")
        return 0
    teaching.ask_twice(open_model(args.model), ours, folder)
    print(f"saved both sets of answers in {folder}. Next: uv run tuney teach-report --runs {folder}")
    return 0


def teach_report(args) -> int:
    ours = load_mix("v2-urgent")
    first, second = teaching.answers(ours, Path(args.runs))
    print(teaching.report(ours, first, second))
    return 0


def merge_adapter(args) -> int:
    out = Path(args.out)
    merge(args.model, args.adapter, out)
    print(f"merged model: {out} ({disk_mb(out)} MB, adapter alone {disk_mb(args.adapter)} MB)")
    return 0


def versions(args) -> int:
    known = Versions(args.file)
    if args.action == "add":
        known.add(args.name, args.adapter, args.note)
    elif args.action == "live":
        known.go_live(args.name)
    elif args.action == "back":
        print(f"rolled back to {known.roll_back()}")
    state, live = known.read(), known.live()
    for name, v in state["versions"].items():
        print(f"{'LIVE' if live and live['name'] == name else '':5}{name:6}{v['adapter']:32}{v.get('note', '')}".rstrip())
    return 0


def serve(args) -> int:
    service = Service(Versions(args.file))
    health = service.health()
    if service.model is None:
        print(health["problem"], file=sys.stderr)
        return 1
    server = make_server(service, args.port)
    print(f"serving {health['serving']} on http://127.0.0.1:{args.port} (this computer only). Ctrl-C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


def canary(args) -> int:
    examples = load_set("canaries")
    text, ok = canaries.report(examples, *canaries.ask_all(args.url, examples))
    print(text)
    return 0 if ok else 1


def compare(args) -> int:
    (ha, xs, ra), (hb, _, rb) = finished_run(args.a), finished_run(args.b)
    if (ha["set"], ha["messages_sha"]) != (hb["set"], hb["messages_sha"]):
        raise RunError(f"these runs used different sets: {ha['set']} and {hb['set']}")
    result = paired(correct(xs, ra), correct(xs, rb))
    a, b = Path(args.a).stem, Path(args.b).stem
    print(f"only {a} right: {result.only_a}", f"only {b} right: {result.only_b}", "p < 0.0001" if result.p < 0.0001 else f"p = {result.p:.4f}",
          sep="\n")
    better = a if result.only_a > result.only_b else b
    print(f"{better} is better on these messages" if result.p < 0.05 else "can't tell them apart on these messages")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tuney", description="The lab for the tuney course.")
    sub = p.add_subparsers(required=True, metavar="command")
    data = sub.add_parser("data", help="look after the labelled messages").add_subparsers(required=True, metavar="action")
    check = data.add_parser("check", help="balance, and leaks between sets")
    check.add_argument("--dir", default=str(DATA))
    check.set_defaults(run=data_check)
    look = data.add_parser("review", help="check the proposed labels, one message at a time")
    look.add_argument("set", choices=["final", "final2", "dev", "valid"])
    look.add_argument("--id", help="check this one message again")
    look.add_argument("--accept-rest", action="store_true", help="accept every unchecked label, recorded as unchecked")
    look.set_defaults(run=data_review)

    def model_options(q) -> None:
        q.add_argument("--model", default="small", help="small, big, mlx:REPO or ollama:NAME")
        q.add_argument("--adapter", help="folder of a trained adapter (mlx models)")
        q.add_argument("--shots", choices=["zero", "few"], default="zero", help="few: show six worked examples first")
        q.add_argument("--max-tokens", type=int, default=300)

    q = sub.add_parser("ask", help="label one message")
    q.add_argument("text")
    model_options(q)
    q.set_defaults(run=ask)

    q = sub.add_parser("eval", help="label a whole set, saving every reply")
    model_options(q)
    q.add_argument("--set", default="dev", choices=["dev", "valid", "final", "final2"])
    q.add_argument("--final", action="store_true", help="unseal the final test set")
    q.add_argument("--out", required=True, help="name of the run file")
    q.add_argument("--runs", default="runs", help="folder for run files")
    q.set_defaults(run=evaluate)

    q = sub.add_parser("train", help="train an adapter for the small model")
    q.add_argument("name", help="a new name for this run")
    q.add_argument("--data", default="v1", help="which training mix to use")
    q.add_argument("--valid", default="valid", help="validation sets, separated by commas")
    q.add_argument("--teacher", default=str(teaching.SAVED), help="folder with the teacher's answers, for --data teacher")
    q.add_argument("--steps", type=int, default=300)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--learning-rate", type=float, default=1e-4)
    q.add_argument("--adapters", default="adapters", help="folder for adapters")
    q.add_argument("--records", default="runs/train", help="folder for training records")
    q.set_defaults(run=train)

    q = sub.add_parser("score", help="score saved runs, without a model")
    q.add_argument("files", nargs="+")
    q.add_argument("--by-intent", action="store_true", help="also score each kind of message separately")
    q.add_argument("--confusion", action="store_true", help="also list which intents were mixed up")
    q.set_defaults(run=show_scores)

    q = sub.add_parser("probe", help="ask 40 questions outside the job, saving every reply")
    q.add_argument("--model", default="small", help="small, big, mlx:REPO or ollama:NAME")
    q.add_argument("--adapter", help="folder of a trained adapter (mlx models)")
    q.add_argument("--out", required=True, help="name of the run file")
    q.add_argument("--runs", default="runs/probes", help="folder for run files")
    q.set_defaults(run=probe)

    q = sub.add_parser("probe-score", help="score saved probe replies, without a model")
    q.add_argument("files", nargs="+")
    q.add_argument("--verdicts", default=str(DATA / "probes" / "verdicts.jsonl"), help="a reader's verdicts on the refusals")
    q.add_argument("--unjudged", action="store_true", help="print the replies that still need a reader")
    q.set_defaults(run=probe_score)

    q = sub.add_parser("teach", help="have a bigger model label the training messages, asking twice")
    q.add_argument("--model", default="big", help="small, big, mlx:REPO or ollama:NAME")
    q.add_argument("--runs", default="runs/teacher", help="folder for its answers")
    q.set_defaults(run=teach)

    q = sub.add_parser("teach-report", help="compare the teacher's saved labels with ours, without a model")
    q.add_argument("--runs", default="runs/teacher", help="folder with its answers")
    q.set_defaults(run=teach_report)

    q = sub.add_parser("merge", help="merge an adapter into its model")
    q.add_argument("--adapter", required=True)
    q.add_argument("--model", default=SMALL, help="the model the adapter goes with")
    q.add_argument("--out", required=True, help="a new folder")
    q.set_defaults(run=merge_adapter)

    q = sub.add_parser("versions", help="list versions, add one, make one live, or go back")
    q.add_argument("--file", default="versions.json")
    act = q.add_subparsers(dest="action", metavar="action")
    add = act.add_parser("add", help="give a trained adapter a version name")
    add.add_argument("name")
    add.add_argument("--adapter", required=True)
    add.add_argument("--note", default="")
    act.add_parser("live", help="make a version live").add_argument("name")
    act.add_parser("back", help="go back to the version that was live before")
    q.set_defaults(run=versions)

    q = sub.add_parser("serve", help="run the live version as a local service")
    q.add_argument("--file", default="versions.json")
    q.add_argument("--port", type=int, default=8017)
    q.set_defaults(run=serve)

    q = sub.add_parser("canary", help="ask the running service ten questions with known answers")
    q.add_argument("--url", default="http://127.0.0.1:8017")
    q.set_defaults(run=canary)

    q = sub.add_parser("compare", help="is one run really better than another?")
    q.add_argument("a")
    q.add_argument("b")
    q.set_defaults(run=compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.run(args)
    except (DataError, RunError, ModelUnavailable, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        again = "start from the beginning" if args.run is train else "carry on"
        print(f"\nStopped. Run the same command again to {again}.", file=sys.stderr)
        return 130
