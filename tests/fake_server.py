"""A scripted HTTP server that stands in for model providers.

It runs on a thread with real sockets, so the SDK, a `ppi` process and any other
program can all talk to it.
"""

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

TIMEOUT = 10


class Barrier:
    """Put one between two chunks to hold the stream open there until `release()`."""

    def __init__(self) -> None:
        self.reached = threading.Event()
        self._released = threading.Event()

    def release(self) -> None:
        self._released.set()

    def hold(self) -> None:
        self.reached.set()
        self._released.wait(TIMEOUT)


@dataclass
class Request:
    path: str
    headers: dict[str, str]
    body: Any


@dataclass
class Reply:
    parts: tuple[str | Barrier, ...]
    status: int
    content_type: str


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.disconnected = threading.Event()
        """Set once a client has closed a connection."""
        self._replies: list[Reply] = []
        self._barriers: list[Barrier] = []

        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                headers = {name.lower(): value for name, value in self.headers.items()}
                fake.requests.append(Request(self.path, headers, body))
                if fake._replies:
                    reply = fake._replies.pop(0)
                else:
                    reply = Reply(("No reply scripted",), 500, "text/plain")
                try:
                    self._send(reply)
                except ConnectionError:
                    self.close_connection = True

            def do_CONNECT(self) -> None:
                """Record what a client that uses this server as its proxy wanted."""
                fake.requests.append(Request(self.path, dict(self.headers), None))
                self.send_error(502)

            do_GET = do_CONNECT

            def _send(self, reply: Reply) -> None:
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for part in reply.parts:
                    if isinstance(part, Barrier):
                        part.hold()
                    else:
                        data = part.encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.write(b"0\r\n\r\n")

            def finish(self) -> None:
                super().finish()
                fake.disconnected.set()

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = threading.Thread(target=self._server.serve_forever, args=(0.01,))
        self._thread.start()

    def reply(
        self,
        *parts: str | Barrier,
        status: int = 200,
        content_type: str = "text/event-stream",
    ) -> None:
        """Queue the answer to the next request. Each string is sent as one chunk."""
        self._barriers += [part for part in parts if isinstance(part, Barrier)]
        self._replies.append(Reply(parts, status, content_type))

    def close(self) -> None:
        for barrier in self._barriers:
            barrier.release()
        self._server.shutdown()
        self._thread.join()
        self._server.server_close()


def sse(event: dict[str, Any]) -> str:
    data = json.dumps(event, ensure_ascii=False)
    return f"event: {event['type']}\ndata: {data}\n\n"


# Event shapes: https://platform.claude.com/docs/en/build-with-claude/streaming
MESSAGE_START = sse(
    {
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": "claude-opus-5-6",
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 25,
                "cache_creation_input_tokens": 3,
                "cache_read_input_tokens": 2,
                "output_tokens": 1,
            },
        },
    }
)


def anthropic_block(
    index: int, block: dict[str, Any], *deltas: dict[str, Any] | Barrier
) -> list[str | Barrier]:
    return [
        sse({"type": "content_block_start", "index": index, "content_block": block}),
        *(
            delta
            if isinstance(delta, Barrier)
            else sse({"type": "content_block_delta", "index": index, "delta": delta})
            for delta in deltas
        ),
        sse({"type": "content_block_stop", "index": index}),
    ]


def anthropic_text(index: int, *parts: str | Barrier) -> list[str | Barrier]:
    return anthropic_block(
        index,
        {"type": "text", "text": ""},
        *(
            part if isinstance(part, Barrier) else {"type": "text_delta", "text": part}
            for part in parts
        ),
    )


def anthropic_stop(reason: str = "end_turn", **delta: Any) -> list[str]:
    return [
        sse(
            {
                "type": "message_delta",
                "delta": {"stop_reason": reason, "stop_sequence": None, **delta},
                "usage": {"output_tokens": 15},
            }
        ),
        sse({"type": "message_stop"}),
    ]


def anthropic_reply(
    *parts: str | Barrier, stop_reason: str = "end_turn"
) -> list[str | Barrier]:
    """A complete Anthropic answer that streams each string as one text delta."""
    return [
        MESSAGE_START,
        *anthropic_text(0, *parts),
        *anthropic_stop(stop_reason),
    ]


def openai_chunk(
    delta: dict[str, Any] | None = None, finish_reason: str | None = None, **more: Any
) -> str:
    """https://platform.openai.com/docs/api-reference/chat-streaming"""
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
    chunk = {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1798102723,
        "model": "local-1",
        "choices": [choice],
        "usage": None,
    }
    return f"data: {json.dumps(chunk | more, ensure_ascii=False)}\n\n"


OPENAI_USAGE = {
    "prompt_tokens": 1000,
    "completion_tokens": 200,
    "total_tokens": 1200,
    "prompt_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100},
    "completion_tokens_details": {"reasoning_tokens": 50},
}


def openai_reply(
    *parts: str | Barrier, finish_reason: str = "stop", **more: Any
) -> list[str | Barrier]:
    """A complete chat completion that streams each string as one delta."""
    return [
        openai_chunk({"role": "assistant", "content": ""}, **more),
        *(
            part
            if isinstance(part, Barrier)
            else openai_chunk({"content": part}, **more)
            for part in parts
        ),
        openai_chunk(finish_reason=finish_reason, **more),
        # The usage follows the finish reason, in a chunk without choices.
        openai_chunk(**more, choices=[], usage=OPENAI_USAGE),
        "data: [DONE]\n\n",
    ]


def openai_tools(
    *deltas: list[dict[str, Any]], finish_reason: str = "tool_calls"
) -> list[str | Barrier]:
    """An answer that calls tools, with one chunk for each list of partial calls."""
    start, *_, stop, usage, done = openai_reply("", finish_reason=finish_reason)
    chunks = [openai_chunk({"tool_calls": delta}) for delta in deltas]
    return [start, *chunks, stop, usage, done]


def openai_call(
    name: str | None = None, arguments: object = "", **more: Any
) -> dict[str, Any]:
    """A call, or the next part of one if it has no name."""
    function = {"arguments": arguments} | ({"name": name} if name else {})
    return {"type": "function", "function": function} | more


def anthropic_tools(
    *calls: tuple[str, dict[str, Any] | str],
    stop_reason: str = "tool_use",
    first_id: int = 0,
) -> list[str | Barrier]:
    """An answer that calls tools, with the IDs toolu_0, toolu_1 and so on.

    Arguments given as a string are sent as they are, so they can be broken JSON.
    """
    parts: list[str | Barrier] = [MESSAGE_START]
    for index, (name, arguments) in enumerate(calls):
        text = arguments if isinstance(arguments, str) else json.dumps(arguments)
        half = len(text) // 2
        parts += anthropic_block(
            index,
            {
                "type": "tool_use",
                "id": f"toolu_{first_id + index}",
                "name": name,
                "input": {},
            },
            {"type": "input_json_delta", "partial_json": text[:half]},
            {"type": "input_json_delta", "partial_json": text[half:]},
        )
    return [*parts, *anthropic_stop(stop_reason)]
