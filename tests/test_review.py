import json

import pytest

from tuney import cli, data
from tuney.data import DataError, Example, load_set
from tuney.models import FakeModel
from tuney.data.review import accept_rest, apply_review, read_decisions, review, review_status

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
    a, b = ({"id": "f-0", "message": "message 0", "label": {**XS[0].label, "urgency": u}} for u in ("high", "normal"))
    assert apply_review(XS, [a, b])[0].urgency == "normal"


@pytest.mark.parametrize("row", ['{"id": "f-9", "message": "x", "label": null}', '{"id": "f-0", "message": "message 0", "label": {"intent": "x"}}',
                                 "oops", "[]", '{"id": "f-0", "label": null}'])
def test_a_damaged_review_file_is_refused(tmp_path, row):
    p = tmp_path / "f.review.jsonl"
    p.write_text(row + "\n")
    with pytest.raises(DataError):
        apply_review(XS, read_decisions(p))


def test_corrections_reach_everything_that_reads_the_set(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "f.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    assert load_set("f") == XS
    row = {"id": "f-1", "message": "message 1", "label": {**XS[1].label, "urgency": "high"}}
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


@pytest.mark.parametrize("cut", [0, 1, 10, 60])
def test_a_file_cut_off_mid_line_can_be_carried_on(tmp_path, cut):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("", "", "q"), quiet)
    p.write_bytes(p.read_bytes()[:-1 - cut])
    for _ in range(2):  # and again after that
        done = review_status(XS, p).checked
        review(XS, p, keys(*[""] * (3 - done)), quiet)
        assert review_status(XS, p).checked == 3


def test_b_goes_back_to_fix_a_slip(tmp_path):
    p = tmp_path / "f.review.jsonl"
    ask = keys("", "b", "u", "", "", "")
    review(XS, p, ask, quiet)
    assert [e.urgency for e in apply_review(XS, read_decisions(p))] == ["high", "normal", "normal"]
    assert ask.left == [] and review_status(XS, p).checked == 3


def test_b_works_after_a_restart_and_shows_the_label_as_corrected(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("u", "", "q"), quiet)
    shown = []
    review(XS, p, keys("b", "q"), lambda *a: shown.append(" ".join(map(str, a))))
    assert any("message 0" in s for s in shown) and "urgency: high" in shown[-1]


def test_b_on_the_first_message_stays_there(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("b", "", "q"), quiet)
    assert review_status(XS, p).checked == 1


def test_one_message_can_be_checked_again_by_id(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "final.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    monkeypatch.setattr("builtins.input", keys("", "", ""))
    cli.main(["data", "review", "final"])
    monkeypatch.setattr("builtins.input", keys("u", ""))
    assert cli.main(["data", "review", "final", "--id", "f-1"]) == 0
    assert [e.urgency for e in load_set("final")] == ["normal", "high", "normal"]
    assert cli.main(["data", "review", "final", "--id", "nope"]) == 1


def test_a_reworded_message_must_be_checked_again(tmp_path):
    p = tmp_path / "f.review.jsonl"
    review(XS, p, keys("u", "", "", ""), quiet)
    changed = [Example("f-0", "something else", "order_status", None, "normal"), *XS[1:]]
    assert review_status(changed, p).checked == 2
    assert apply_review(changed, read_decisions(p)) == changed


def test_data_check_counts_corrected_labels(tmp_path, capsys):
    (tmp_path / "f.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    review(XS, tmp_path / "f.review.jsonl", keys("u", "", "q"), quiet)
    assert cli.main(["data", "check", "--dir", str(tmp_path)]) == 0
    assert "f: 3 messages, 1 urgent" in capsys.readouterr().out


def test_accepting_the_rest_is_kept_apart_from_checking(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "final.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    monkeypatch.setattr("builtins.input", keys("u", "", "q"))
    cli.main(["data", "review", "final"])
    capsys.readouterr()
    for _ in range(2):  # doing it twice changes nothing
        assert cli.main(["data", "review", "final", "--accept-rest"]) == 0
        assert "1 of 3 checked, 1 changed, 0 skipped, 2 accepted without an individual check" in capsys.readouterr().out
    s = review_status(XS, tmp_path / "final.review.jsonl")
    assert (s.checked, s.accepted) == (1, 2)
    assert [e.urgency for e in load_set("final")] == ["high", "normal", "normal"]


def test_an_accepted_label_can_still_be_checked_later(tmp_path):
    p = tmp_path / "f.review.jsonl"
    accept_rest(XS, p)
    ask = keys("u", "", "q")
    review(XS, p, ask, quiet)
    s = review_status(XS, p)
    assert (s.checked, s.accepted, s.changed) == (1, 2, 1)


def test_an_accepted_label_for_reworded_text_does_not_count(tmp_path):
    p = tmp_path / "f.review.jsonl"
    accept_rest(XS, p)
    changed = [Example("f-0", "something else", "order_status", None, "normal"), *XS[1:]]
    assert review_status(changed, p).accepted == 2


@pytest.mark.parametrize("value", ["false", '"yes"', "1", "null"])
def test_accepted_must_be_exactly_true(tmp_path, value):
    p = tmp_path / "f.review.jsonl"
    row = json.dumps({"id": "f-0", "message": "message 0", "label": XS[0].label})
    p.write_text(row[:-1] + f', "accepted": {value}}}\n')
    with pytest.raises(DataError):
        read_decisions(p)


def test_the_final_set_opens_once_every_label_is_checked_or_accepted(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "final.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    review(XS, tmp_path / "final.review.jsonl", keys("", "q"), quiet)
    monkeypatch.setattr(cli, "open_model", lambda *a: FakeModel([("{}", "stop")] * 3))
    go = ["eval", "--set", "final", "--final", "--out", "x", "--runs", str(tmp_path / "r")]
    assert cli.main(go) == 2
    accept_rest(XS, tmp_path / "final.review.jsonl")
    assert cli.main(go) == 0


def test_an_accepted_row_needs_a_label(tmp_path):
    p = tmp_path / "f.review.jsonl"
    p.write_text('{"id": "f-0", "message": "message 0", "label": null, "accepted": true}\n')
    with pytest.raises(DataError):
        read_decisions(p)


def test_the_fresh_final_set_is_sealed_too(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setattr(cli, "open_model", lambda *a: pytest.fail("the model must not be opened"))
    (tmp_path / "final2.jsonl").write_text("".join(e.to_json() + "\n" for e in XS))
    args = ["eval", "--set", "final2", "--out", "x", "--runs", str(tmp_path / "runs")]
    assert cli.main(args) == 2 and "--final" in capsys.readouterr().err
    assert cli.main([*args, "--final"]) == 2 and "0 of 3" in capsys.readouterr().err
