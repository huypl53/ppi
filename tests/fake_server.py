"""A scripted HTTP server that stands in for model providers.

It runs on a thread with real sockets, so the SDK, a `ppi` process and any other
program can all talk to it.
"""

import json
import re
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


class Drop(Barrier):
    """Put one between two chunks to break the connection there."""

    def hold(self) -> None:
        raise ConnectionError


@dataclass
class Request:
    path: str
    headers: dict[str, str]
    body: Any
    raw: bytes = b""


@dataclass
class Reply:
    parts: tuple[str | Barrier, ...]
    status: int
    content_type: str
    to: str = ""


REQUIRED = {
    "message": {"role", "content"},
    "reasoning": {"id", "summary"},
    "function_call": {"call_id", "name", "arguments"},
    "function_call_output": {"call_id", "output"},
    # Pi 1.11.0 also sends these two.
    "additional_tools": {"tools"},
    "configuration_update": {"reasoning"},
}
"""What each input item of the Responses API needs."""


class ResponsesHistory:
    """What OpenAI's Responses API refuses, given what it answered before.

    From its documentation and published types, and from the errors that people report.
    """

    def __init__(self) -> None:
        self._reasoning: dict[str, tuple[str, dict[str, Any]]] = {}
        """The model and the item, by ID."""
        self._needs: dict[str, str] = {}
        """The reasoning that came right before an item, by the ID of the item."""

    def learn(self, model: str, reply: Reply) -> None:
        text = "".join(part for part in reply.parts if isinstance(part, str))
        previous: dict[str, Any] = {}
        for line in text.split("\n"):
            if not line.startswith('data: {"type": "response.'):
                continue
            event = json.loads(line.removeprefix("data: "))
            if event["type"] == "response.output_item.done":
                item = event["item"]
                if item["type"] == "reasoning":
                    self._reasoning[item["id"]] = (model, item)
                elif previous.get("type") == "reasoning" and "id" in item:
                    self._needs[item["id"]] = previous["id"]
                previous = item
            # The last event has the encrypted content too, and some servers send it
            # only there.
            for item in event.get("response", {}).get("output", []):
                if item["type"] == "reasoning":
                    self._reasoning[item["id"]] = (model, item)

    def refuse(self, body: dict[str, Any]) -> str | None:
        if body.get("max_output_tokens", 16) < 16:
            return "Invalid 'max_output_tokens': expected a value >= 16."
        for tool in body.get("tools", []):
            if not {"name", "parameters", "strict"} <= tool.keys():
                return "Missing required parameter in 'tools'."
        ids: set[str] = set()
        calls: set[str] = set()
        waiting: set[str] = set()
        reasoning = ""
        for item in body["input"]:
            kind = item.get("type", "message" if "role" in item else None)
            if kind not in REQUIRED:
                return f"Invalid 'type': {kind!r}."
            if missing := REQUIRED[kind] - item.keys():
                return f"Missing required parameter {min(missing)!r} of a {kind}."
            if error := self._refuse_id(kind, item.get("id"), ids):
                return error
            follows = kind in ("reasoning", "function_call")
            if reasoning and not (follows or item.get("role") == "assistant"):
                break
            if kind == "reasoning":
                reasoning = item["id"]
                # Nothing is stored, so it cannot be looked up by its ID.
                is_known = self._reasoning.get(reasoning) == (body["model"], item)
                if not (is_known and item.get("encrypted_content")):
                    return f"The encrypted content for item {reasoning} is not valid."
                continue
            reasoning = ""
            if kind == "message":
                if error := self._refuse_message(item):
                    return error
            elif kind == "function_call":
                call = item["call_id"]
                if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", call) or call in calls:
                    return f"Invalid 'call_id': {call!r}."
                if not re.fullmatch("[a-zA-Z0-9_-]{1,64}", item["name"]):
                    return f"Invalid 'name': {item['name']!r}."
                json.loads(item["arguments"])
                calls.add(call)
                waiting.add(call)
            elif kind == "function_call_output":
                call = item["call_id"]
                if call not in waiting:
                    return f"No tool call found for function call output {call}."
                if not isinstance(item["output"], str):
                    return "Invalid 'output'."
                waiting.remove(call)
            if waiting and item.get("role") == "user":
                break
        if reasoning:
            return (
                f"Item '{reasoning}' of type 'reasoning' was provided without its "
                "required following item."
            )
        if waiting:
            return f"No tool output found for function call {min(waiting)}."
        return None

    def _refuse_id(self, kind: str, id_: str | None, ids: set[str]) -> str | None:
        if id_ is None:
            return None
        prefix = {"message": "msg_", "reasoning": "rs_", "function_call": "fc_"}
        # Only the length of a call_id is documented. Pi keeps to the same one here.
        if not (
            id_.startswith(prefix.get(kind, ""))
            and re.fullmatch("[a-zA-Z0-9_-]{1,64}", id_)
        ):
            return f"Invalid 'id': {id_!r}."
        if id_ in ids:
            return f"Duplicate item found with id {id_}."
        ids.add(id_)
        if (needed := self._needs.get(id_)) and needed not in ids:
            return (
                f"Item '{id_}' of type '{kind}' was provided without its required "
                f"'reasoning' item: '{needed}'."
            )
        return None

    def _refuse_message(self, item: dict[str, Any]) -> str | None:
        if isinstance(item["content"], str):
            return None
        is_assistant = item["role"] == "assistant"
        allowed = {"output_text"} if is_assistant else {"input_text", "input_image"}
        if any(part["type"] not in allowed for part in item["content"]):
            expected = "output_text" if is_assistant else "input_text"
            return f"Invalid 'content': supported values are {expected!r}."
        if not is_assistant and any(
            part["type"] == "input_image" and not part.get("image_url")
            for part in item["content"]
        ):
            return "Invalid 'image_url': expected a value."
        if is_assistant and not {"id", "status"} <= item.keys():
            return "Missing required parameter of an output message."
        return None


class FakeServer:
    def __init__(self) -> None:
        self.requests: list[Request] = []
        self.proxy_status = 502
        self.disconnected = threading.Event()
        """Set once a client has closed a connection."""
        self._replies: list[Reply] = []
        self._choosing = threading.Lock()
        self._responses = ResponsesHistory()
        self._barriers: list[Barrier] = []

        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(raw)
                headers = {name.lower(): value for name, value in self.headers.items()}
                fake.requests.append(Request(self.path, headers, body, raw))
                is_responses = self.path.endswith("/responses")
                if is_responses and (error := fake._responses.refuse(body)):
                    refusal = {"error": {"message": error, "code": None}}
                    reply = Reply((json.dumps(refusal),), 400, "application/json")
                else:
                    reply = fake._next_reply(body)
                if is_responses:
                    fake._responses.learn(body["model"], reply)
                try:
                    self._send(reply)
                except ConnectionError:
                    self.close_connection = True

            def do_CONNECT(self) -> None:
                """Record what a client that uses this server as its proxy wanted."""
                fake.requests.append(Request(self.path, dict(self.headers), None))
                self.send_error(fake.proxy_status)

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
        # Daemon: a script that fails before `close` would otherwise never end.
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    def reply(
        self,
        *parts: str | Barrier,
        status: int = 200,
        content_type: str = "text/event-stream",
        to: str = "",
    ) -> None:
        """Queue the answer to the next request. Each string is sent as one chunk.

        With `to`, it is for the next request of a conversation whose first message has
        that text, because several sessions can talk at the same time. Such a reply goes
        before those without `to`, also before earlier ones.
        """
        self._barriers += [part for part in parts if isinstance(part, Barrier)]
        self._replies.append(Reply(parts, status, content_type, to))

    def _next_reply(self, body: Any) -> Reply:
        first = json.dumps((body.get("messages") or [None])[0])
        with self._choosing:
            fitting = [reply for reply in self._replies if reply.to in first]
            if not fitting:
                return Reply(("No reply scripted",), 500, "text/plain")
            chosen = next((reply for reply in fitting if reply.to), fitting[0])
            self._replies = [item for item in self._replies if item is not chosen]
            return chosen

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


RESPONSES_USAGE = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 600, "cache_write_tokens": 100},
    "output_tokens": 200,
    "output_tokens_details": {"reasoning_tokens": 50},
    "total_tokens": 1200,
}


def responses_message(id_: str, text: str, **more: Any) -> dict[str, Any]:
    content = [{"type": "output_text", "text": text, "annotations": []}]
    return {
        **{"type": "message", "id": id_, "role": "assistant", "status": "completed"},
        "content": content,
        **more,
    }


def responses_reasoning(id_: str, summary: str = "") -> dict[str, Any]:
    texts = [{"type": "summary_text", "text": summary}] if summary else []
    return {
        **{"type": "reasoning", "id": id_, "summary": texts},
        "encrypted_content": f"encrypted-{id_}",
    }


def responses_call(id_: str, call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        **{"type": "function_call", "id": id_, "call_id": call_id, "name": name},
        **{"arguments": arguments, "status": "completed"},
    }


def responses_item(
    index: int, item: dict[str, Any], barrier: Barrier | None = None
) -> list[str | Barrier]:
    """The events of one output item, whose text comes in two halves.

    https://developers.openai.com/api/docs/guides/streaming-responses
    """
    place = {"output_index": index, "item_id": item.get("id")}
    if item["type"] == "message":
        name, start, text = "output_text", {"content": []}, item["content"][0]["text"]
    elif item["type"] == "reasoning":
        name, start = (
            "reasoning_summary_text",
            {"summary": [], "encrypted_content": "x"},
        )
        text = "".join(part["text"] for part in item["summary"])
    else:
        name, start = "function_call_arguments", {"arguments": ""}
        text = item["arguments"]
    half = len(text) // 2
    if "encrypted_content" not in item:
        start.pop("encrypted_content", None)
    started = item | start | {"status": "in_progress"}
    first, second = (
        sse({"type": f"response.{name}.delta", **place, "delta": part})
        for part in (text[:half], text[half:])
    )
    added = {
        "type": "response.output_item.added",
        "output_index": index,
        "item": started,
    }
    done = {"type": "response.output_item.done", "output_index": index, "item": item}
    middle = [barrier] if barrier else []
    return [sse(added), first, *middle, second, sse(done)]


def responses_start() -> str:
    response = {"id": "resp_1", "status": "in_progress", "usage": None}
    return sse({"type": "response.created", "response": response})


def responses_end(status: str = "completed", **more: Any) -> str:
    response = {"id": "resp_1", "status": status, "usage": RESPONSES_USAGE} | more
    return sse({"type": f"response.{status}", "response": response})


def responses_reply(
    *items: dict[str, Any], barrier: Barrier | None = None
) -> list[str | Barrier]:
    """A complete answer of the Responses API."""
    parts = [
        part
        for index, item in enumerate(items)
        for part in responses_item(index, item, barrier)
    ]
    return [responses_start(), *parts, responses_end()]
