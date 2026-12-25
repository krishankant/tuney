"""The scripts the chapters tell you to run still run on the saved replies, and print what the chapters show."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("script,args,chapter", [
    ("ch05/compare_mixes.py", [], "05"), ("ch05/compare_mixes.py", ["300"], "05"), ("ch05/what_was_missed.py", [], "05"),
    ("ch07/compare_labels.py", [], "07"), ("ch07/compare_labels.py", ["dev"], "07"), ("ch09/decision_table.py", [], "09"),
])
def test_output_matches_the_chapter(script, args, chapter):
    out = subprocess.run([sys.executable, ROOT / "examples" / script, *args], cwd=ROOT, capture_output=True, text=True, check=True)
    page = next((ROOT / "concepts").glob(f"{chapter}-*.md")).read_text()
    assert out.stdout.strip("\n") in page


@pytest.mark.parametrize("command,chapter", [
    ("teach-report", "07"), ("score --by-intent runs/ch04-v1.jsonl", "05"),
    ("probe-score runs/probes/untuned.jsonl runs/probes/tuned-s0.jsonl runs/probes/tuned-s1.jsonl runs/probes/tuned-s2.jsonl", "06"),
])
def test_command_output_matches_the_chapter(command, chapter, capsys, monkeypatch):
    from tuney import cli
    monkeypatch.chdir(ROOT)
    assert cli.main(command.split()) == 0
    assert capsys.readouterr().out.strip("\n") in next((ROOT / "concepts").glob(f"{chapter}-*.md")).read_text()


def test_every_page_is_in_the_site_menu():
    menu = (ROOT / "mkdocs.yml").read_text()
    assert [p.name for p in sorted((ROOT / "concepts").glob("*.md")) if f"concepts/{p.name}" not in menu] == []


def test_self_check_answers_are_turned_into_a_list_on_the_site():
    """Markdown inside an HTML block is left raw by the site builder unless the block asks for it."""
    sys.path.insert(0, str(ROOT / "site_hooks"))
    import links
    for page in (ROOT / "concepts").glob("*.md"):
        made = links.answers_as_markdown(page.read_text())
        assert made.count('<details markdown="1">') == page.read_text().count("<details>") >= 1
