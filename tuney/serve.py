"""A small local service: a message goes in, and a checked record comes out, or a clear "no"."""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import TCPServer

from .grade import parse_reply
from .grade.record import why_unusable
from .models import open_model
from .prompt import messages
from .versions import VersionError, Versions, check_unchanged

LONGEST_BODY, LONGEST_MESSAGE, MAX_TOKENS = 20_000, 2_000, 100


class Service:
    def __init__(self, versions: Versions, open_it=open_model):
        self.versions, self.open_it = versions, open_it
        self.model, self.serving, self.problem = None, None, None
        self.loaded = None  # the exact version in memory, not only its name

    def refresh(self) -> None:
        """Follow the live version. If the new one can't be loaded, keep serving the old one."""
        try:
            live = self.versions.live()
            if live is None:
                raise VersionError("no version is live: uv run tuney versions live NAME")
            wanted = (live["name"], live["model"], live["adapter_sha"])
            if wanted != self.loaded:
                check_unchanged(live["name"], live)
                self.model, self.serving = self.open_it(f"mlx:{live['model']}", live["adapter"]), live["name"]
                self.loaded = wanted
            self.problem = None
        except Exception as e:  # whatever went wrong, a version that works must keep working
            self.problem = str(e) or type(e).__name__

    def label(self, message: str) -> tuple[int, dict]:
        self.refresh()
        if self.model is None:
            return 503, {"ok": False, "why": self.problem}
        text, finish = self.model.reply(messages(message, []), MAX_TOKENS)
        parsed = parse_reply(text)
        record = parsed.label
        why = "the reply was cut off" if finish == "length" else why_unusable(message, record)
        if why is None and not parsed.clean:  # there may be a second record in it, saying something else
            why = "the reply had more in it than one record"
        if why:
            return 422, {"ok": False, "why": why, "version": self.serving}
        return 200, {"ok": True, "record": record, "version": self.serving}

    def health(self) -> dict:
        self.refresh()
        return {"serving": self.serving, "problem": self.problem}


def read_message(body: bytes) -> str | None:
    """The message, or None if the request isn't exactly {"message": "some text"}."""
    try:
        value = json.loads(body.decode("utf-8"))
        text = value["message"] if isinstance(value, dict) and set(value) == {"message"} else None
        if isinstance(text, str) and text.strip() and len(text) <= LONGEST_MESSAGE:
            text.encode("utf-8")  # half of a character pair is legal JSON, but isn't text
            return text
    except (ValueError, RecursionError):
        pass
    return None


class LocalServer(HTTPServer):
    def server_bind(self) -> None:
        """HTTPServer looks up this computer's full network name here, which can take seconds and isn't needed."""
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def make_server(service: Service, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 10  # requests are answered one at a time, so a silent client mustn't block the rest

        def answer(self, status: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def refuse(self, status: int, why: str) -> None:
            self.answer(status, {"ok": False, "why": why})

        def do_GET(self) -> None:
            if self.path != "/health":
                return self.refuse(404, "try GET /health or POST /label")
            health = service.health()
            self.answer(200 if health["serving"] else 503, health)

        def do_POST(self) -> None:
            if self.path != "/label":
                return self.refuse(404, "try POST /label")
            if self.headers.get_content_type() != "application/json":
                return self.refuse(415, "send application/json")
            size = self.headers.get("Content-Length", "")
            if not (size.isascii() and size.isdigit()):
                return self.refuse(400, "Content-Length is missing or wrong")
            if len(size) > 9 or int(size) > LONGEST_BODY:
                return self.refuse(413, f"at most {LONGEST_BODY} bytes")
            body = self.rfile.read(int(size))
            if len(body) != int(size):
                return self.refuse(400, "the request was cut short")
            message = read_message(body)
            if message is None:
                return self.refuse(400, f'send {{"message": "..."}} with 1 to {LONGEST_MESSAGE} characters')
            try:
                status, body = service.label(message)
            except Exception as e:  # one bad reply mustn't stop the service
                print(f"the model failed: {type(e).__name__}", file=sys.stderr)
                status, body = 500, {"ok": False, "why": "the model failed"}
            self.answer(status, body)

        def log_message(self, form: str, *args) -> None:
            pass  # customers' messages stay out of logs

    return LocalServer(("127.0.0.1", port), Handler)  # this computer only
