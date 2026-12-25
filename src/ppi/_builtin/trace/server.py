"""The server of the page. It only reads, and only what it was given an address for.

It listens on 127.0.0.1, but other users of the computer can reach that too, and a
session can hold secrets. So each address has a random part, without which there is
nothing.
"""

import re
import secrets
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .reader import read_trace

PAGE = Path(__file__).parent / "page"

TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css"}

HOST = re.compile(r"(localhost|127\.0\.0\.1)(:\d+)?", re.IGNORECASE)
"""Any other name was made to point here by a web page that wants to read the answer."""

HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src data:; base-uri 'none'; "
    "form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    error_message_format = ""

    def do_GET(self) -> None:
        status, kind, body, tag = self._answer()
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        if status != 304:  # There, it would be the length of what is not sent.
            self.send_header("Content-Length", str(len(body)))
        if tag:
            self.send_header("ETag", tag)
        for name, value in HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _answer(self) -> tuple[int, str, bytes, str]:
        """The status, the type, the content, and what names this state of the session."""
        nothing = 404, "text/plain", b"", ""
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or not HOST.fullmatch(hosts[0]):
            return nothing
        key, _, name = self.path.partition("?")[0][1:].partition("/")
        assert isinstance(self.server, Server)
        path = self.server.sessions.get(key)
        if path is None:
            return nothing
        if name == "session":
            # shortcut: each change sends the whole session, send only what is new when
            # long ones make that slow.
            try:
                # Before reading, so that what is written meanwhile is new the next time.
                stat = path.stat()
                tag = f'"{stat.st_mtime_ns}-{stat.st_size}"'
                if self.headers.get("If-None-Match") == tag:
                    return 304, "application/json", b"", tag
                return 200, "application/json", read_trace(path), tag
            except Exception as error:  # noqa: BLE001 - the page shows it
                text = f"Could not read {path}: {error}"
                return 500, "text/plain", text.encode("utf-8", "replace"), ""
        file = PAGE / (name or "index.html")
        # Only what is right there, so that no name leads out of the directory.
        if file not in PAGE.iterdir() or file.suffix not in TYPES:
            return nothing
        return 200, TYPES[file.suffix], file.read_bytes(), ""

    def log_message(self, format: str, *args: object) -> None:
        """The terminal belongs to the conversation."""


class Server(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.sessions: dict[str, Path] = {}
        """By the random part of the address."""
        threading.Thread(target=self.serve_forever, args=(0.1,), daemon=True).start()

    def server_bind(self) -> None:
        # That of HTTPServer asks the DNS for the name of the host, which can take long.
        socketserver.TCPServer.server_bind(self)

    def handle_error(self, request: object, client_address: object) -> None:
        """A browser that went away. What cannot be read is told to the page."""

    def address(self, path: Path) -> str:
        """The same one for the same file."""
        path = path.resolve()
        known = (key for key, other in self.sessions.items() if other == path)
        key = next(known, None) or secrets.token_urlsafe(16)
        self.sessions[key] = path
        return f"http://127.0.0.1:{self.server_address[1]}/{key}/"

    def close(self) -> None:
        self.shutdown()
        self.server_close()
