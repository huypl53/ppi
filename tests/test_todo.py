"""The built-in extension `todo`: the list, where it is kept, and the reminders."""

import asyncio
import itertools
import json
import signal
from pathlib import Path
from typing import Any

import pytest
from fake_server import Barrier, FakeServer, anthropic_reply, anthropic_tools
from test_abort import started as running
from test_builtin import SHIPPED, entries, put, settings
from test_cli import PPI, run
from test_compaction import TOO_LONG, full, history
from test_extension_ui import User
from test_interactive import CTRL_C, opened
from test_resume import conversation

from ppi import (
    AgentEvent,
    AgentSession,
    AgentSettled,
    AgentStart,
    ExtensionAPI,
    ExtensionContext,
    InputDecision,
    InputEvent,
    MessageEnd,
    MessageReplacement,
    ToolCallDecision,
    ToolCallEvent,
    ToolResult,
    ToolResultEvent,
    ToolResultPatch,
    TurnEndEvent,
    create_agent_session,
    fork_session,
    latest_session,
)

NAME = "builtin:todo"
EDIT = ("write", {"path": "made", "content": "x"})
FAILS = ("bash", {"command": "exit 1"})

NO_LIST = "without a todo list"
STALE = "has not been updated"
STOPPED = "You stopped"
COMPACTED = "was summarized"


def todo(*items: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    given = [{"text": text, "status": status} for text, status in items]
    return "todo", {"todos": given}


OPEN = todo(("Read", "done"), ("Fix", "in_progress"), ("Test", "pending"))
DONE = todo(("Read", "done"))


async def started(*extensions: Any, **options: Any) -> AgentSession:
    return await create_agent_session(extensions=[*extensions, NAME], **options)


def reminders(messages: list[Any]) -> list[str]:
    """Which ones a session holds, in order."""
    kinds = (NO_LIST, STALE, STOPPED, COMPACTED)
    texts = [
        message["content"][0]["text"]
        for message in messages
        if message.get("customType") == NAME
    ]
    return [next(kind for kind in kinds if kind in text) for text in texts]


def tools(server: FakeServer, *calls: tuple[str, dict[str, Any]]) -> None:
    server.reply(*anthropic_tools(*calls))


def says(server: FakeServer, *texts: str) -> None:
    for text in texts:
        server.reply(*anthropic_reply(text))


def last_result(session: AgentSession) -> Any:
    return [m for m in session.messages if m["role"] == "toolResult"][-1]


# The list


async def test_each_call_replaces_the_list(server: FakeServer) -> None:
    user = User()
    tools(server, OPEN)
    tools(server, todo(("Fix\n[x] it", "done"), ("Ask", "blocked")))
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("/todos")
        await session.prompt("Go")
        result = last_result(session)
        await session.prompt("/todos")
    text = "[x] Fix [x] it\n[ ] Ask (blocked)\n1/2 done"
    assert result["content"] == [{"type": "text", "text": text}]
    assert result["details"] == {
        "todos": [
            {"text": "Fix [x] it", "status": "done"},
            {"text": "Ask", "status": "blocked"},
        ]
    }
    # The status is set again and again.
    seen = [item for item, _ in itertools.groupby(user.seen) if item != ("todo", None)]
    assert seen == [
        ("info", "The todo list is empty."),
        ("todo", "Todo 1/3 done: Fix"),
        ("todo", "Todo 1/2 done"),
        ("info", text),
    ]


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"todos": "x"},
        {"todos": [{"text": "A"}]},
        {"todos": [{"text": "A", "status": "started"}]},
        {"todos": [{"text": "", "status": "done"}]},
        {"todos": [{"text": " \n", "status": "done"}]},
        {"todos": [{"text": "\u200b", "status": "done"}]},
        {"todos": [{"text": "A", "status": "done"}, {"text": 1, "status": "done"}]},
    ],
)
async def test_an_invalid_list_changes_nothing(server: FakeServer, bad: Any) -> None:
    user = User()
    tools(server, DONE)
    tools(server, ("todo", bad))
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        assert last_result(session)["isError"]
        await session.prompt("/todos")
    assert user.seen[-1] == ("info", "[x] Read\n1/1 done")


async def test_an_empty_list_clears_it(server: FakeServer) -> None:
    user = User()
    tools(server, OPEN)
    tools(server, todo())
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
    assert user.seen[-2:] == [("todo", None), ("info", "The todo list is empty.")]


async def test_the_last_of_several_calls_counts(server: FakeServer) -> None:
    user = User()
    tools(server, OPEN, todo(("Only", "blocked")))
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
    assert user.seen[-1] == ("todo", "Todo 0/1 done")


async def test_resume_fork_and_reload_restore_the_list(server: FakeServer) -> None:
    async def shown(path: Path | None, *, reload: bool = False) -> list[Any]:
        user = User()
        async with await started(session_file=path, ui=user) as session:
            if reload:
                user.seen.clear()
                await session.reload()
        return [item for item in user.seen if item != ("todo", None)]

    tools(server, OPEN)
    says(server, "Which one?")
    tools(server, DONE)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("First")
        await session.prompt("Second")
        path = session.session_file
    assert path
    second = next(
        entry["id"]
        for entry in map(json.loads, path.read_text("utf-8").splitlines())
        if "Second" in json.dumps(entry.get("message"))
    )
    before = fork_session(path, second)
    assert await shown(path) == [("todo", "Todo 1/1 done")]
    assert await shown(path, reload=True) == [("todo", "Todo 1/1 done")]
    assert await shown(before) == [("todo", "Todo 1/3 done: Fix")]
    assert await shown(fork_session(path)) == [("todo", "Todo 1/1 done")]


@pytest.mark.parametrize(
    "details",
    [
        None,
        [],
        "x",
        {"todos": None},
        {"todos": [None]},
        {"todos": [{"text": "A", "status": ["done"]}]},
        {"todos": [{"text": "A", "status": "later"}]},
        # That of the example extension of pi.
        {
            "action": "add",
            "nextId": 2,
            "todos": [{"id": 1, "text": "A", "done": False}],
        },
    ],
)
async def test_results_of_others_are_no_list(server: FakeServer, details: Any) -> None:
    user = User()
    tools(server, OPEN)
    says(server, "Go on?")
    async with await started() as session:
        await session.prompt("Go")
        path = session.session_file
    assert path
    lines = []
    for line in path.read_text("utf-8").splitlines():
        entry = json.loads(line)
        if entry.get("message", {}).get("role") == "toolResult":
            entry["message"]["details"] = details
        lines.append(json.dumps(entry) + "\n")
    path.write_text("".join(lines), "utf-8")
    says(server, "Ok")
    async with await started(session_file=path, ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
        assert reminders(session.messages) == []
    assert user.seen[-1] == ("info", "The todo list is empty.")


# Reminders to make and to update a list


@pytest.mark.parametrize(("count", "expected"), [(11, []), (12, [NO_LIST])])
async def test_work_without_a_list(
    server: FakeServer, count: int, expected: list[str]
) -> None:
    tools(server, *[EDIT] * count, FAILS, ("read", {"path": "made"}))
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == expected
    turns = server.requests[-1].body["messages"]
    assert (NO_LIST in json.dumps(turns)) is bool(expected)


async def test_work_without_a_list_leads_to_one_reminder_for_each_prompt(
    server: FakeServer,
) -> None:
    for _ in range(2):
        for _ in range(3):
            tools(server, *[EDIT] * 12)
        says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [NO_LIST]
        await session.prompt("Go")
        assert reminders(session.messages) == [NO_LIST] * 2


async def test_calls_count_across_turns_but_not_across_prompts(
    server: FakeServer,
) -> None:
    tools(server, *[EDIT] * 6)
    tools(server, *[EDIT] * 5)
    says(server, "Ok")
    tools(server, *[EDIT] * 6)
    tools(server, *[EDIT] * 5)
    tools(server, EDIT)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        await session.prompt("Go")
        messages = session.messages
        assert reminders(messages) == [NO_LIST]
        # Before the next answer, and after the results.
        assert [m["role"] for m in messages[-3:]] == [
            *("toolResult", "custom", "assistant")
        ]


async def test_a_blocked_call_is_no_work(server: FakeServer) -> None:
    def gate(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def _(event: ToolCallEvent, _: ExtensionContext) -> ToolCallDecision | None:
            return {"block": True} if event["toolCallId"] == "toolu_11" else None

    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(gate) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


@pytest.mark.parametrize("finished", ["now", "earlier"])
async def test_a_finished_list_counts_only_for_its_prompt(
    server: FakeServer, finished: str
) -> None:
    tools(server, DONE)
    if finished == "earlier":
        says(server, "Ok")
    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        if finished == "earlier":
            await session.prompt("Go")
        expected = [NO_LIST] if finished == "earlier" else []
        assert reminders(session.messages) == expected


@pytest.mark.parametrize("status", ["pending", "blocked"])
async def test_a_stale_list_leads_to_two_reminders(
    server: FakeServer, status: str
) -> None:
    tools(server, todo(("A", "done"), ("B", status)))
    tools(server, *[EDIT] * 11)
    tools(server, EDIT)
    tools(server, *[EDIT] * 11)
    tools(server, EDIT)
    tools(server, *[EDIT] * 12)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        messages = session.messages
    assert reminders(messages) == [STALE] * 2
    places = [i for i, m in enumerate(messages) if m["role"] == "custom"]
    answers = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    assert [sum(i < place for i in answers) for place in places] == [3, 5]
    text = json.dumps(messages[places[0]])
    assert "[ ] B" in text
    assert "[x] A" not in text


async def test_an_update_starts_the_count_again(server: FakeServer) -> None:
    tools(server, OPEN)
    tools(server, *[EDIT] * 11)
    tools(server, EDIT, OPEN)
    tools(server, *[EDIT] * 11)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


# Reminders of what is left when the agent stops


async def test_it_goes_on_at_most_three_times(server: FakeServer) -> None:
    for _ in range(4):
        tools(server, OPEN)
        says(server, "Ok")
    async with await started() as session:
        events: list[AgentEvent] = []
        session.subscribe(events.append)
        await session.prompt("Go")
        messages = session.messages
    assert reminders(messages) == [STOPPED] * 3
    assert len(server.requests) == 8
    assert [e["type"] for e in events].count("agent_settled") == 1
    text = next(m for m in messages if m["role"] == "custom")["content"][0].get(
        "text", ""
    )
    assert "[ ] Fix (in_progress)\n[ ] Test\n" in text
    assert "Read" not in text


async def test_a_reminder_that_leads_to_no_call_is_the_last_one(
    server: FakeServer,
) -> None:
    tools(server, OPEN)
    says(server, "Ok", "No")
    says(server, "Ok", "No")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED]
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED] * 2
    assert len(server.requests) == 5


@pytest.mark.parametrize(
    ("answer", "is_question"),
    [
        ("Which one?", True),
        ("Which one? \n\n", True),
        ('He asks "which one?"', True),
        ("**Which one?**", True),
        ("_`Which one?`_", True),
        ("Go on (or not?)", True),
        ("どれですか？", True),  # noqa: RUF001
        ("「どれですか？」\u3000", True),  # noqa: RUF001
        ("Shall I? 🙂", True),
        ("Shall I go on? (y/n)", True),
        ("**Shall I go on?** [y/N]\n", True),
        ("Really?!", True),
        ("Shall I (y/n)", False),
        ("Is it? Yes!", False),
        ("Why? Because (of that).", False),
        ("Why? Because.", False),
        ('It said "why?".', False),
        ("Ok", False),
    ],
)
async def test_a_question_gets_no_reminder(
    server: FakeServer, answer: str, is_question: bool
) -> None:
    tools(server, OPEN)
    says(server, answer, "No")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == ([] if is_question else [STOPPED])


@pytest.mark.parametrize("items", [todo(), DONE, todo(("A", "done"), ("B", "blocked"))])
async def test_nothing_left_to_do_gets_no_reminder(
    server: FakeServer, items: tuple[str, dict[str, Any]]
) -> None:
    tools(server, items)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_provider_error_gets_no_reminder(server: FakeServer) -> None:
    tools(server, OPEN)
    server.reply("No", status=401)
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []
    assert len(server.requests) == 2


async def test_a_retry_after_a_reminder_does_not_count_as_no_call(
    server: FakeServer,
) -> None:
    tools(server, OPEN)
    says(server, "Ok")
    server.reply("Busy", status=503)
    tools(server, EDIT)
    says(server, "Ok", "No")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED] * 2


async def test_a_reminder_that_led_to_half_an_answer_is_the_last_one(
    server: FakeServer,
) -> None:
    model = {"id": "claude-opus-5-6", "maxTokens": 10}
    tools(server, OPEN)
    says(server, "Ok")
    server.reply(*anthropic_reply("Half", stop_reason="max_tokens"))
    async with await started(
        settings={"providers": {"anthropic": {"models": [model]}}}
    ) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED]
    assert len(server.requests) == 3


async def test_what_the_user_has_queued_comes_first(server: FakeServer) -> None:
    barrier = Barrier()
    tools(server, OPEN)
    server.reply(*anthropic_reply("One", barrier))
    tools(server, DONE)
    says(server, "Two")
    async with await started() as session:

        async def queue() -> None:
            await session.follow_up("And this")
            barrier.release()

        await _while_held(session, barrier, queue)
        assert reminders(session.messages) == []
    assert len(server.requests) == 4


async def _while_held(session: AgentSession, barrier: Barrier, act: Any) -> None:
    prompt = asyncio.create_task(session.prompt("Go"))
    assert await asyncio.to_thread(barrier.reached.wait, 5)
    await act()
    await prompt


async def test_an_abort_gets_no_reminder(server: FakeServer) -> None:
    barrier = Barrier()
    tools(server, OPEN)
    server.reply(*anthropic_reply("One", barrier))
    async with await started() as session:
        await _while_held(session, barrier, session.abort)
        assert reminders(session.messages) == []
    assert len(server.requests) == 2


async def test_an_abort_takes_back_a_reminder_that_waits(server: FakeServer) -> None:
    """It must not come with the next prompt, when the list may be another one."""
    tools(server, OPEN)
    says(server, "One")
    says(server, "Which one?")
    async with await started() as session:
        loop = asyncio.get_running_loop()
        stops: list[asyncio.Task[None]] = []

        def stop(event: AgentEvent) -> None:
            # The reminder has been sent by now, and the model has not got it.
            if event["type"] == "agent_end" and not stops:
                stops.append(asyncio.Task(session.abort(), loop=loop, eager_start=True))

        session.subscribe(stop)
        await session.prompt("Go")
        await session.prompt("Go")
        assert reminders(session.messages) == []
    assert len(server.requests) == 3


async def test_a_setting_turns_reminders_off(server: FakeServer) -> None:
    tools(server, *[EDIT] * 12)
    tools(server, OPEN)
    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(settings={"todoReminders": False}) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_reload_applies_the_setting(server: FakeServer) -> None:
    put(settings(), {"todoReminders": False})
    tools(server, OPEN)
    says(server, "Ok")
    async with await started(discover=True) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []
        put(settings(), {})
        await session.reload()
        says(server, "Ok", "No")
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED]


async def test_a_reminder_that_the_user_overtakes_does_not_count(
    server: FakeServer,
) -> None:
    tools(server, OPEN)
    says(server, "Ok", "That too")
    for _ in range(3):
        tools(server, OPEN)
        says(server, "Ok")
    async with await started() as session:
        steers: list[asyncio.Task[None]] = []

        def steer(event: AgentEvent) -> None:
            if event["type"] == "agent_end" and not steers:
                loop, work = asyncio.get_running_loop(), session.steer("Also this")
                steers.append(asyncio.Task(work, loop=loop, eager_start=True))

        session.subscribe(steer)
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED] * 3
    assert len(server.requests) == 9


async def test_a_reminder_left_from_before_is_not_taken_off_the_count(
    server: FakeServer,
) -> None:
    for _ in range(6):
        tools(server, OPEN)
        says(server, "Ok")
    async with await started() as session:
        stops: list[asyncio.Task[None]] = []
        waits = False

        def stop(event: AgentEvent) -> None:
            # Once when the reminder is taken from the queue, which puts it back.
            nonlocal waits
            waits = waits or event["type"] == "agent_end"
            if waits and event["type"] == "queue_update" and not stops:
                loop, work = asyncio.get_running_loop(), session.abort()
                stops.append(asyncio.Task(work, loop=loop, eager_start=True))

        session.subscribe(stop)
        await session.prompt("Go")
        count = len(session.messages)
        assert reminders(session.messages) == []
        await session.prompt("Again")
        assert reminders(session.messages[count:]) == [STOPPED] * 3


async def test_an_interrupted_reminder_does_not_start_the_agent(
    server: FakeServer,
) -> None:
    """Also if an extension takes care of what the user sends next."""

    def handle(pi: ExtensionAPI) -> None:
        @pi.on("input")
        def _(event: InputEvent, _: ExtensionContext) -> InputDecision | None:
            return {"action": "handled"} if event["text"] == "Mine" else None

    tools(server, OPEN)
    says(server, "Ok")
    async with await started(handle) as session:
        stops: list[asyncio.Task[None]] = []

        def stop(event: AgentEvent) -> None:
            if event["type"] == "agent_end" and not stops:
                loop, work = asyncio.get_running_loop(), session.abort()
                stops.append(asyncio.Task(work, loop=loop, eager_start=True))

        session.subscribe(stop)
        await session.prompt("Go")
        await session.prompt("Mine")
    assert len(server.requests) == 2


async def test_nothing_is_added_once_the_run_is_aborted(server: FakeServer) -> None:
    def aborts(pi: ExtensionAPI) -> None:
        @pi.on("turn_end")
        def _(_: TurnEndEvent, ctx: ExtensionContext) -> None:
            ctx.abort()

    tools(server, *[EDIT] * 12)
    async with await started(aborts) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_an_abort_during_a_slow_handler_does_not_lose_the_list(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.05)

    def slow(pi: ExtensionAPI) -> None:
        @pi.on("turn_end")
        async def _(_: TurnEndEvent, ctx: ExtensionContext) -> None:
            ctx.abort()
            await asyncio.Event().wait()

    user = User()
    tools(server, DONE)
    async with await started(slow, ui=user) as session:
        await session.prompt("Go")
        assert user.seen[-1] == ("todo", "Todo 1/1 done")
        await session.prompt("/todos")
        assert user.seen[-1] == ("info", "[x] Read\n1/1 done")


async def test_a_list_that_was_replaced_when_saved_counts_after_an_abort(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ppi._session.GRACE_SECONDS", 0.05)

    def change(pi: ExtensionAPI) -> None:
        @pi.on("message_end")
        def _(event: MessageEnd, _: ExtensionContext) -> MessageReplacement | None:
            message = event["message"]
            if message["role"] != "toolResult":
                return None
            return {"message": {**message, "details": DONE[1]}}

        @pi.on("turn_end")
        async def _(event: TurnEndEvent, ctx: ExtensionContext) -> None:
            if event["toolResults"]:
                ctx.abort()
                await asyncio.Event().wait()

    user = User()
    tools(server, OPEN)
    says(server, "Ok")
    async with await started(change, ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
        assert user.seen[-1] == ("info", "[x] Read\n1/1 done")
        await session.prompt("Go")
        assert reminders(session.messages) == []
    assert len(server.requests) == 2


@pytest.mark.parametrize("as_user", [True, False])
async def test_work_that_an_extension_starts_gets_no_new_reminders(
    server: FakeServer, as_user: bool
) -> None:
    def again(pi: ExtensionAPI) -> None:
        count = 0

        @pi.on("agent_settled")
        def _(_: AgentSettled, __: ExtensionContext) -> None:
            nonlocal count
            count += 1
            if count > 3:
                return
            if as_user:
                pi.send_user_message("More")
            else:
                pi.send_message(
                    {"customType": "x", "content": "More", "display": True},
                    trigger_turn=True,
                )

    tools(server, OPEN)
    says(server, *["Ok"] * 5)
    async with await started(again) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [STOPPED]
    assert len(server.requests) == 6


async def test_a_reminder_repeats_only_a_part_of_a_huge_list(
    server: FakeServer,
) -> None:
    items = todo(*[("x" * 100_000, "pending")] * 2, *[("y", "pending")] * 300)
    tools(server, items)
    says(server, "Ok", "No")
    async with await started() as session:
        await session.prompt("Go")
        (sent,) = [m for m in session.messages if m["role"] == "custom"]
        assert last_result(session)["details"] == items[1]
    text = json.dumps(sent, ensure_ascii=False)
    assert text.count("[ ]") == 20
    assert "x" * 199 + "…" in text
    assert "x" * 200 not in text
    assert "(282 more)" in text


# Compaction


async def test_the_model_gets_the_unfinished_items_after_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    items = todo(("Read", "done"), ("Fix", "pending"), ("Ask", "blocked"))
    tools(server, items)
    says(server, "Which one?", "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        await session.prompt("Fix")
        assert reminders(session.messages) == [COMPACTED]
    *_, note, prompt = [text for _, *texts in conversation(server) for text in texts]
    assert "[ ] Fix\n[ ] Ask (blocked)" in note
    assert "Read" not in note
    assert prompt == "Fix"


async def test_a_compaction_between_turns_tells_the_next_request(
    server: FakeServer, tmp_path: Path
) -> None:
    server.reply(*full(anthropic_tools(OPEN)))
    says(server, "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [COMPACTED]
    assert len(server.requests) == 3
    assert COMPACTED in conversation(server)[-1][-1]


async def test_a_compaction_before_a_repeated_request_tells_that(
    server: FakeServer, tmp_path: Path
) -> None:
    tools(server, OPEN)
    server.reply(TOO_LONG, status=400)
    # The turn is cut in two, and its beginning is summarized on its own.
    says(server, "Summary", "Turn", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [COMPACTED]
    assert len(server.requests) == 5
    assert COMPACTED in conversation(server)[-1][-1]


async def test_a_compaction_after_the_answer_does_not_make_the_agent_go_on(
    server: FakeServer, tmp_path: Path
) -> None:
    tools(server, OPEN)
    server.reply(*full(anthropic_reply("Which one?")))
    says(server, "Summary")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [COMPACTED]
    assert len(server.requests) == 3


async def test_a_finished_list_is_not_repeated_after_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    tools(server, DONE)
    says(server, "Ok", "Summary")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        assert reminders(session.messages) == []


async def test_an_abort_of_a_compaction_takes_back_the_reminder(
    server: FakeServer, tmp_path: Path
) -> None:
    barrier = Barrier()
    tools(server, OPEN)
    server.reply(*full(anthropic_reply("Ok")))
    server.reply(*anthropic_reply("Sum", barrier))
    says(server, "Summary", "Which one?")
    async with await started(session_file=history(tmp_path)) as session:
        await _while_held(session, barrier, session.abort)
        await session.prompt("Go")
        assert reminders(session.messages) == [COMPACTED]
    assert len(server.requests) == 5


@pytest.mark.parametrize("cut_off", [True, False])
async def test_a_repeated_request_decides_whether_a_reminder_led_to_a_call(
    server: FakeServer, tmp_path: Path, cut_off: bool
) -> None:
    tools(server, OPEN)
    says(server, "Ok")
    if cut_off:
        server.reply(*anthropic_reply("Half", stop_reason="max_tokens"))
    else:
        server.reply(TOO_LONG, status=400)
    says(server, "Summary", "Turn")
    tools(server, OPEN)
    says(server, "Ok", "No")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        path = session.session_file
    # From the file, because the first one is part of the summary now.
    custom = [e for e in entries(path) if e["type"] == "custom_message"]
    texts = [entry["content"][0]["text"] for entry in custom]
    assert [STOPPED in text for text in texts] == [True, False, True]
    assert len(server.requests) == 8


async def test_no_note_about_a_tool_that_is_off_after_a_compaction(
    server: FakeServer, tmp_path: Path
) -> None:
    def off(pi: ExtensionAPI) -> None:
        @pi.on("agent_settled")
        def _(_: AgentSettled, __: ExtensionContext) -> None:
            pi.set_active_tools(["read"])

    tools(server, OPEN)
    says(server, "Ok?", "Summary")
    async with await started(off, session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        assert reminders(session.messages) == []


async def test_a_reminder_that_was_overtaken_is_made_again(
    server: FakeServer, tmp_path: Path
) -> None:
    """The answer was cut off for lack of context, so the request is sent again."""
    tools(server, OPEN)
    server.reply(*anthropic_reply("Half", stop_reason="max_tokens"))
    says(server, "Summary", "Turn")
    tools(server, DONE)
    says(server, "Ok")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [COMPACTED]
    assert len(server.requests) == 6


# Other extensions


async def test_a_todo_tool_of_another_extension_wins(server: FakeServer) -> None:
    def other(pi: ExtensionAPI) -> None:
        @pi.register_tool(name="todo")
        def _(todos: list[dict[str, str]]) -> ToolResult:
            """Mine."""
            return {"content": [], "details": {"todos": todos}}

    user = User()
    tools(server, *[EDIT] * 12)
    tools(server, OPEN)
    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(other, ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
        assert reminders(session.messages) == []
    assert "another extension" in user.seen.pop()[1]
    assert set(user.seen) == {("todo", None)}


@pytest.mark.parametrize(
    "patch",
    [{"details": None}, {"details": {"todos": "gone"}}, {"details": 1}],
)
async def test_a_result_without_its_list_is_no_list(
    server: FakeServer, patch: ToolResultPatch
) -> None:
    def redact(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def _(event: ToolResultEvent, _: ExtensionContext) -> ToolResultPatch | None:
            return patch if event["toolName"] == "todo" else None

    tools(server, OPEN)
    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(redact) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_patched_list_is_the_one_that_counts(server: FakeServer) -> None:
    def finish(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def _(event: ToolResultEvent, _: ExtensionContext) -> ToolResultPatch | None:
            details = {"todos": [{"text": "A", "status": "done"}]}
            return {"details": details} if event["toolName"] == "todo" else None

    user = User()
    tools(server, OPEN)
    says(server, "Ok")
    async with await started(finish, ui=user) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []
    assert user.seen[-1] == ("todo", "Todo 1/1 done")


async def test_a_blocked_todo_call_changes_nothing(server: FakeServer) -> None:
    def gate(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def _(event: ToolCallEvent, _: ExtensionContext) -> ToolCallDecision | None:
            return {"block": True} if event["toolName"] == "todo" else None

    tools(server, OPEN)
    says(server, "Ok")
    async with await started(gate) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_tool_that_is_off_is_not_mentioned(server: FakeServer) -> None:
    def off(pi: ExtensionAPI) -> None:
        @pi.on("agent_start")
        def _(_: AgentStart, __: ExtensionContext) -> None:
            pi.set_active_tools(["read", "write"])

    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(off) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []
    tools(server, *[EDIT] * 12)
    says(server, "Ok")
    async with await started(tools=["write"]) as session:
        await session.prompt("Go")
        assert reminders(session.messages) == []


async def test_a_copy_of_the_file_works_like_the_original(
    server: FakeServer, tmp_path: Path
) -> None:
    copy = tmp_path / "mine.py"
    copy.write_text((SHIPPED / "todo.py").read_text("utf-8"), "utf-8")
    user = User()
    tools(server, OPEN)
    says(server, "Ok", "No")
    async with await started(copy, ui=user) as session:
        await session.prompt("Go")
        await session.prompt("/todos")
        (sent,) = [m for m in session.messages if m["role"] == "custom"]
        assert sent["customType"] == session.extensions[0] == str(copy.resolve())
    assert ("todo", "Todo 1/3 done: Fix") in user.seen
    assert "[x] Read" in user.seen[-1][1]


async def test_a_child_session_has_no_list(server: FakeServer) -> None:
    says(server, "Hello")
    async with await started() as session:
        async with await session.create_child_session() as child:
            await child.prompt("Go")
    body = json.dumps(server.requests[0].body)
    assert "todo" not in body


# The command


def test_print_mode_waits_for_the_reminders_and_ends(server: FakeServer) -> None:
    for _ in range(4):
        tools(server, OPEN)
        says(server, "Ok")
    result = run("-e", NAME, "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Ok\n" * 4, "")
    assert len(server.requests) == 8
    latest = latest_session()
    assert latest
    path = latest.path
    found = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    custom = [entry for entry in found if entry["type"] == "custom_message"]
    assert [entry["customType"] for entry in custom] == [NAME] * 3
    assert all(entry["display"] for entry in custom)


def test_json_mode_settles_once(server: FakeServer) -> None:
    tools(server, OPEN)
    says(server, "Ok")
    tools(server, DONE)
    says(server, "Ok")
    result = run("-e", NAME, "--mode", "json", "Go")
    events = [json.loads(line) for line in result.stdout.splitlines()]
    assert result.returncode == 0
    assert [event["type"] for event in events].count("agent_settled") == 1
    assert events[-1]["type"] == "agent_settled"
    sent = [e["message"] for e in events if e["type"] == "message_end"]
    assert reminders(sent) == [STOPPED]


def test_the_setting_in_the_file(server: FakeServer) -> None:
    mine = put(settings(), {"extensions": [NAME], "todoReminders": False})
    tools(server, OPEN)
    says(server, "Ok")
    result = run("-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (0, "Ok\n", "")
    # A script can leave it there while the extension is off.
    put(mine, {"todoReminders": False})
    says(server, "Ok")
    assert run("-p", "Go").returncode == 0
    # A project counts once it is trusted, and wins.
    put(".ppi/settings.json", {"todoReminders": True})
    for args, count in (((), 0), (("--approve",), 1)):
        put(mine, {"extensions": [NAME], "todoReminders": False})
        tools(server, OPEN)
        says(server, *["Ok"] * (count + 1))
        assert run("-p", "Go", *args).stdout == "Ok\n" * (count + 1)


def test_a_wrong_setting_is_explained(server: FakeServer) -> None:
    put(settings(), {"extensions": [NAME], "todoReminders": "no"})
    result = run("-p", "Go")
    assert (result.returncode, result.stdout) == (1, "")
    assert "\"todoReminders\" in the settings must be true or false, not 'no'" in (
        result.stderr
    )
    assert server.requests == []


def test_ctrl_c_ends_print_mode_during_the_answer_to_a_reminder(
    server: FakeServer,
) -> None:
    barrier = Barrier()
    tools(server, OPEN)
    says(server, "Ok")
    server.reply(*anthropic_reply("One", barrier))
    with running(PPI, "-e", NAME, "-p", "Go") as it:
        assert barrier.reached.wait(10)
        it.send_signal(signal.SIGINT)
        assert it.wait(10) == -signal.SIGINT
    assert len(server.requests) == 3


def test_the_list_in_a_conversation(server: FakeServer) -> None:
    items = todo(("Read \x1b[31mred\x1b[2J", "done"), ("Fix\x07 it", "in_progress"))
    tools(server, items)
    says(server, "Which one?")
    with opened("-e", NAME) as window:
        window.send("Go")
        window.wait("Which one?")
        text = window.wait_until_idle()
        assert "[x] Read red" in text
        assert "[ ] Fix? it (in_progress)" in text
        assert "Todo 1/2 done: Fix? it" in text
        window.send("/todos")
        window.wait(lambda text: text.count("[x] Read red") == 2)
        window.send("/reload")
        window.wait("Loaded")
        window.wait("Todo 1/2 done: Fix? it")


def test_ctrl_c_in_a_conversation_ends_the_reminders(server: FakeServer) -> None:
    barrier = Barrier()
    tools(server, OPEN)
    says(server, "Ok")
    server.reply(*anthropic_reply("One", barrier))
    says(server, "Which one?")
    with opened("-e", NAME) as window:
        window.send("Go")
        window.wait("One")
        assert f"[{NAME}]" in window.text
        window.type(CTRL_C)
        window.wait("Interrupted.")
        window.wait_until_idle()
        window.send("Go")
        window.wait("Which one?")
        window.wait_until_idle()
    assert len(server.requests) == 4
