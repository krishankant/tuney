import json

import pytest

from tuney import cli, data
from tuney.data import DataError, Example, load_set
from tuney.data.review import apply_review, read_decisions, review, review_status

XS = [Example(f"f-{i}", f"message {i}", "order_status", None, "normal") for i in range(3)]


def keys(*items):
    """Stands in for the keyboard: gives each line in turn, or raises it."""
    left = list(items)

    def ask(prompt=""):
        item = left.pop(0)
        if isinstance(item, type) and issubclass(item, BaseException):
            raise item
        return item
    ask.left = left
    return ask


def quiet(*_):
    pass


def test_enter_accepts_every_label(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("", "", ""), quiet)
    s = review_status(XS, p)
    assert (s.checked, s.changed, s.skipped, s.total) == (3, 0, 0, 3)
    assert apply_review(XS, read_decisions(p)) == XS


def test_fields_can_be_changed_before_accepting(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS[:1], p, keys("i", "3", "o", "1042", "u", ""), quiet)
    (got,) = apply_review(XS[:1], read_decisions(p))
    assert got.label == {"intent": "damaged_item", "order_id": "1042", "urgency": "high"}
    assert review_status(XS[:1], p).changed == 1


def test_invalid_values_are_asked_for_again(tmp_path):
    p = tmp_path / "f.review.jsonl"
    ask = keys("x", "i", "9", "", "two", "2", "o", "10a", "١٢", "none", "")
    review(XS[:1], p, ask, quiet)
    (got,) = apply_review(XS[:1], read_decisions(p))
    assert (got.intent, got.order_id) == ("return_request", None) and ask.left == []


@pytest.mark.parametrize("stop", ["q", KeyboardInterrupt, EOFError])
def test_stopping_keeps_what_was_done_and_restarting_carries_on(tmp_path, stop):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("", stop), quiet)
    assert review_status(XS, p).checked == 1
    shown = []
    review(XS, p, keys("", ""), lambda *a: shown.append(" ".join(map(str, a))))
    assert review_status(XS, p).checked == 3
    assert not any("message 0" in s for s in shown)


def test_stopping_halfway_through_a_change_does_not_save_it(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("u", KeyboardInterrupt), quiet)
    assert review_status(XS, p).checked == 0


def test_skipped_messages_come_back(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("s", "", ""), quiet)
    s = review_status(XS, p)
    assert (s.checked, s.skipped) == (2, 1)
    review(XS, p, keys(""), quiet)
    assert review_status(XS, p).checked == 3 and review_status(XS, p).skipped == 0


def test_last_decision_for_a_message_wins():
    a, b = ({"id": "f-0", "label": {**XS[0].label, "urgency": u}} for u in ("high", "normal"))
    assert apply_review(XS, [a, b])[0].urgency == "normal"


@pytest.mark.parametrize("row", ['{"id": "f-9", "label": null}', '{"id": "f-0", "label": {"intent": "x"}}', "oops", "[]"])
def test_a_damaged_review_file_is_refused(tmp_path, row):
    p = tmp_path / "f.review.jsonl"
    p.write_text(row + "\n")
    with pytest.raises(DataError):
        apply_review(XS, read_decisions(p))


def test_corrections_reach_everything_that_reads_the_set(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "f.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    assert load_set("f") == XS
    row = {"id": "f-1", "label": {**XS[1].label, "urgency": "high"}}
    (tmp_path / "f.review.jsonl").write_text(json.dumps(row) + "\n")
    assert [e.urgency for e in load_set("f")] == ["normal", "high", "normal"]


def test_final_set_stays_sealed_until_every_label_is_checked(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setattr(cli, "open_model", lambda *a: pytest.fail("the model must not be opened"))
    (tmp_path / "final.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    args = ["eval", "--set", "final", "--final", "--out", "x", "--runs", str(tmp_path / "runs")]
    assert cli.main(args) == 2
    assert "0 of 3" in capsys.readouterr().err


def test_review_command_reports_progress(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "final.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    monkeypatch.setattr("builtins.input", keys("", "q"))
    assert cli.main(["data", "review", "final"]) == 0
    assert "1 of 3 checked" in capsys.readouterr().out
