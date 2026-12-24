import json
import sys
from pathlib import Path

import httpx
import pytest

from tuney.data import INTENTS
from tuney.models import ModelUnavailable, open_model
from tuney.models.ollama import OllamaModel
from tuney.prompt import fixed_shots, messages

ROOT = Path(__file__).parents[1]
CHAT = [{"role": "user", "content": "hi"}]


def ollama(handler):
    return OllamaModel("llama3.2:3b", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_prompt_is_the_one_used_in_the_trial():
    row = json.loads((ROOT / "trial/data/test.jsonl").read_text().splitlines()[0])["messages"]
    assert messages(row[1]["content"], []) == row[:2]


def test_shots_are_shown_as_earlier_turns():
    m = messages("Where is 1?", fixed_shots()[:1])
    assert [x["role"] for x in m] == ["system", "user", "assistant", "user"]
    assert set(json.loads(m[2]["content"])) == {"intent", "order_id", "urgency"}


def test_shots_never_come_from_dev():
    shots = fixed_shots()
    assert all(s.id.startswith("t1-") for s in shots)
    assert sorted(s.intent for s in shots) == sorted(INTENTS)
    assert {s.urgency for s in shots} == {"high", "normal"}


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_ollama_reports_why_the_reply_ended(reason):
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": "{}"}, "done_reason": reason})

    assert ollama(handler).reply(CHAT, 300) == ("{}", reason)
    assert seen["options"]["temperature"] == 0 and seen["options"]["num_predict"] == 300 and seen["stream"] is False


def test_ollama_not_running_says_how_to_start_it():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ModelUnavailable, match="ollama serve"):
        ollama(handler).reply(CHAT, 10)


def test_ollama_model_not_installed_says_how_to_get_it():
    with pytest.raises(ModelUnavailable, match="ollama pull llama3.2:3b"):
        ollama(lambda r: httpx.Response(404, json={"error": "not found"})).reply(CHAT, 10)


@pytest.mark.parametrize("response", [httpx.Response(500, text="boom"), httpx.Response(200, text="<html>"),
                                      httpx.Response(200, json={"error": "x"})])
def test_ollama_bad_answers_are_one_clear_error(response):
    with pytest.raises(ModelUnavailable, match="Ollama"):
        ollama(lambda r: response).reply(CHAT, 10)


def test_missing_mlx_says_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlx_lm", None)
    with pytest.raises(ModelUnavailable, match="uv sync --extra mlx"):
        open_model("small")


@pytest.mark.parametrize("name", ["", "gpt", "mlx:", "ollama:"])
def test_unknown_model_name_is_refused(name):
    with pytest.raises(ValueError, match="small"):
        open_model(name)


@pytest.mark.live
@pytest.mark.parametrize("name", ["small", "big"])
def test_real_model_replies(name):
    text, finish = open_model(name).reply(messages("Where is order 1042?", []), 300)
    assert text and finish in ("stop", "length")
