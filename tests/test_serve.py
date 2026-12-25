import json
import socket
import threading

import httpx
import pytest

from tuney import canary, cli
from tuney.data import load_set
from tuney.models import FakeModel, ModelUnavailable
from tuney.serve import Service, make_server
from tuney.versions import Versions


def said(intent="order_status", order_id=None, urgency="normal"):
    return json.dumps({"intent": intent, "order_id": order_id, "urgency": urgency}), "stop"


@pytest.fixture
def versions(tmp_path):
    v = Versions(tmp_path / "versions.json")
    for n in ("v1", "v2"):
        (tmp_path / n).mkdir()
        (tmp_path / n / "adapters.safetensors").write_bytes(n.encode())
        v.add(n, tmp_path / n)
    v.go_live("v1")
    return v


@pytest.fixture
def start(versions):
    servers = []

    def go(scripts):
        """`scripts` says what each version's model will reply."""
        service = Service(versions, open_it=lambda model, adapter: FakeModel(scripts[adapter.rsplit("/", 1)[-1]]))
        server = make_server(service, port=0)
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"
    yield go
    for s in servers:
        s.shutdown()
        s.server_close()


def post(url, message="Where is 1042?"):
    return httpx.post(f"{url}/label", json={"message": message})


def test_a_good_reply_becomes_a_record(start):
    r = post(start({"v1": [said(order_id="1042")]}))
    assert r.status_code == 200
    assert r.json() == {"ok": True, "record": {"intent": "order_status", "order_id": "1042", "urgency": "normal"}, "version": "v1"}


@pytest.mark.parametrize("reply", [
    ("", "stop"), ("sorry", "stop"), said("refund"), said(order_id="1043"), said(order_id="null"), said(urgency="low"),
    (said()[0], "length"), ('{"intent": "order_status"}', "stop"),
])
def test_an_unusable_reply_is_never_passed_on(start, reply):
    r = post(start({"v1": [reply]}))
    assert r.status_code == 422 and r.json()["ok"] is False and r.json()["why"] and "record" not in r.json()


@pytest.mark.parametrize("body", [
    b"", b"{", b"[]", b"null", b"{}", b'{"message": 5}', b'{"message": ""}', b'{"message": "  "}', b'{"message": null}',
    b'\xff\xfe', b'{"message": "\\ud800"}', b'{"message": "hi", "x": 1}', b'{"message": "' + b"a" * 2001 + b'"}', b"[" * 9000,
])
def test_a_bad_request_is_refused_and_the_service_carries_on(start, body):
    url = start({"v1": [said()]})
    r = httpx.post(f"{url}/label", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["ok"] is False
    assert post(url).status_code == 200


def test_other_refusals(start):
    url = start({"v1": [said()]})
    assert httpx.post(f"{url}/label", content=b"x" * 20001, headers={"content-type": "application/json"}).status_code == 413
    assert httpx.post(f"{url}/label", content=b'{"message": "hi"}', headers={"content-type": "text/plain"}).status_code == 415
    assert httpx.get(f"{url}/nope").status_code == 404 and httpx.post(f"{url}/nope", json={}).status_code == 404
    assert post(url).status_code == 200


def test_a_bad_length_header_is_refused(start):
    url = start({"v1": [said()]})
    with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])), timeout=5) as s:
        s.sendall(b"POST /label HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: -5\r\n\r\n")
        assert b" 400 " in s.recv(200)


def test_a_model_that_fails_gives_an_error_not_a_crash(start):
    url = start({"v1": [RuntimeError("boom"), said()]})
    assert post(url).status_code == 500
    assert post(url).status_code == 200


def test_a_new_live_version_is_used_without_a_restart_and_so_is_a_roll_back(start, versions):
    url = start({"v1": [said()] * 2, "v2": [said("cancel_order")]})
    assert post(url).json()["version"] == "v1"
    versions.go_live("v2")
    assert post(url).json()["version"] == "v2"
    versions.roll_back()
    assert post(url).json()["version"] == "v1"


def test_if_the_new_version_cannot_load_the_old_one_keeps_serving(versions):
    def opener(model, adapter):
        if adapter.endswith("v2"):
            raise ModelUnavailable("no room")
        return FakeModel([said()] * 3)
    service = Service(versions, open_it=opener)
    assert service.label("hi")[1]["version"] == "v1"
    versions.go_live("v2")
    assert service.label("hi")[1]["version"] == "v1"
    assert "no room" in service.health()["problem"]
    versions.path.write_text("{")
    assert service.label("hi")[1]["version"] == "v1"


def test_nothing_live_means_no_service(tmp_path):
    status, body = Service(Versions(tmp_path / "none.json"), open_it=lambda *a: pytest.fail("no")).label("hi")
    assert status == 503 and "live" in body["why"]


def answers(change=lambda label: label):
    return [(json.dumps(change(dict(e.label))), "stop") for e in load_set("canaries")]


def test_canaries_pass_a_good_version_and_stop_a_model_that_never_says_urgent(start, capsys):
    url = start({"v1": answers()})
    assert cli.main(["canary", "--url", url]) == 0
    assert "10/10" in capsys.readouterr().out
    url = start({"v1": answers(lambda x: {**x, "urgency": "normal"})})
    assert cli.main(["canary", "--url", url]) == 1
    assert "0/4" in capsys.readouterr().out


@pytest.mark.parametrize("right,urgent,ok", [(8, 3, True), (7, 4, False), (10, 2, False)])
def test_the_canary_rule(right, urgent, ok):
    assert canary.passes(right, urgent) is ok


def test_canary_says_when_nothing_is_running(capsys):
    assert cli.main(["canary", "--url", "http://127.0.0.1:1"]) == 1
    assert "tuney serve" in capsys.readouterr().err


@pytest.mark.parametrize("text", [
    said()[0] + said(urgency="high")[0], "Example: " + said()[0] + " Answer: " + said("cancel_order")[0], "Sure! " + said()[0],
])
def test_a_reply_with_anything_around_the_record_is_not_passed_on(start, text):
    r = post(start({"v1": [(text, "stop")]}))
    assert r.status_code == 422 and "record" not in r.json()


def test_the_same_version_name_with_other_weights_is_loaded_again(versions, tmp_path):
    service = Service(versions, open_it=lambda m, adapter: FakeModel([said("cancel_order" if adapter.endswith("v2") else "order_status")]))
    assert service.label("hi")[1]["record"]["intent"] == "order_status"
    versions.path.unlink()
    versions.add("v1", tmp_path / "v2")
    versions.go_live("v1")
    assert service.label("hi")[1]["record"]["intent"] == "cancel_order"


@pytest.mark.parametrize("length,body,status", [("9" * 5000, b"{}", b" 413 "), ("60", b'{"message": "hi"}', b" 400 ")])
def test_a_huge_or_untrue_length_gets_an_answer(start, length, body, status):
    url = start({"v1": [said()]})
    with socket.create_connection(("127.0.0.1", int(url.rsplit(":", 1)[1])), timeout=5) as s:
        s.sendall(b"POST /label HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: " + length.encode() + b"\r\n\r\n" + body)
        s.shutdown(socket.SHUT_WR)
        assert status in s.recv(200)
    assert post(url).status_code == 200


def test_the_canary_fails_if_the_live_version_could_not_be_loaded(start, versions, capsys):
    url = start({"v1": answers()})
    post_ok = httpx.get(f"{url}/health").json()
    assert post_ok["serving"] == "v1"
    versions.go_live("v2")  # there is no script for v2, so opening it fails and v1 keeps serving
    assert cli.main(["canary", "--url", url]) == 1
    assert "could not be loaded" in capsys.readouterr().out
