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
    ToolExecutionEnd,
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


def update(*changes: tuple[int, str]) -> tuple[str, dict[str, Any]]:
    return "todo", {
        "update": [{"id": id_, "status": status} for id_, status in changes]
    }


SEVEN = todo(
    ("Read the issue", "done"),
    ("Classify the special cases", "done"),
    ("Write the test", "pending"),
    ("Fix the loop", "pending"),
    ("Fix the reminder", "pending"),
    ("Run the suite", "pending"),
    ("Write the docs", "pending"),
)
AFTER = todo(
    ("Read the issue", "done"),
    ("Classify the special cases", "done"),
    ("Write the test", "done"),
    ("Fix the loop", "in_progress"),
    ("Fix the reminder", "pending"),
    ("Run the suite", "pending"),
    ("Write the docs", "pending"),
)
LISTED = "\n".join(
    [
        "1. [x] Read the issue",
        "2. [x] Classify the special cases",
        "3. [x] Write the test",
        "4. [ ] Fix the loop (in_progress)",
        "5. [ ] Fix the reminder",
        "6. [ ] Run the suite",
        "7. [ ] Write the docs",
        "3/7 done: Fix the loop",
    ]
)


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


def text_of(result: Any) -> str:
    """The text of a tool result."""
    return result["content"][0]["text"]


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
    # Only the progress, because the model has just written the list.
    assert result["content"] == [{"type": "text", "text": "1/2 done"}]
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
        ("info", "1. [x] Fix [x] it\n2. [ ] Ask (blocked)\n1/2 done"),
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
    assert user.seen[-1] == ("info", "1. [x] Read\n1/1 done")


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
    assert "2. [ ] Fix (in_progress)\n3. [ ] Test\n" in text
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
        assert user.seen[-1] == ("info", "1. [x] Read\n1/1 done")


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
        assert user.seen[-1] == ("info", "1. [x] Read\n1/1 done")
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
    assert "2. [ ] Fix\n3. [ ] Ask (blocked)" in note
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


# Update of single items


async def test_a_whole_list_costs_only_the_progress_in_the_result(
    server: FakeServer,
) -> None:
    user = User()
    tools(server, SEVEN)
    tools(server, update((3, "done"), (4, "in_progress")))
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        first, second = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    # What the model writes, and what it reads back.
    assert len(json.dumps(SEVEN[1])) > len(
        json.dumps(update((3, "done"), (4, "in_progress"))[1])
    )
    assert first["content"] == [{"type": "text", "text": "2/7 done"}]
    assert first["details"] == SEVEN[1]
    assert second["isError"] is False
    assert second["content"] == [
        {
            "type": "text",
            "text": "3/7 done: Fix the loop\n4. [ ] Fix the loop (in_progress)\n"
            "5. [ ] Fix the reminder\n6. [ ] Run the suite\n7. [ ] Write the docs",
        }
    ]
    assert second["details"] == AFTER[1]
    assert user.seen[-2:] == [
        ("todo", "Todo 3/7 done: Fix the loop"),
        ("info", LISTED),
    ]
    # The schema has no anyOf or oneOf at the top, and nothing required.
    (tool,) = [t for t in server.requests[0].body["tools"] if t["name"] == "todo"]
    assert set(tool["input_schema"]) == {"type", "properties"}
    assert set(tool["input_schema"]["properties"]) == {"todos", "update", "add"}


async def test_an_empty_update_shows_the_list(server: FakeServer) -> None:
    tools(server, SEVEN)
    tools(server, update())
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        first, second = [m for m in session.messages if m["role"] == "toolResult"]
    assert first["details"] == second["details"] == SEVEN[1]
    assert text_of(second).startswith("2/7 done\n3. [ ] Write the test\n")


@pytest.mark.parametrize(
    "bad",
    [
        # An unknown number, also one beyond and zero.
        update((8, "done")),
        update((0, "done")),
        update((3, "done"), (9, "done")),
        # The same number twice, also with the same status.
        update((3, "done"), (3, "pending")),
        update((3, "done"), (3, "done")),
        # Both, and neither.
        ("todo", {"todos": DONE[1]["todos"], "update": [{"id": 3, "status": "done"}]}),
        ("todo", {}),
        # An update that is not a list, or whose items are not what they should be.
        ("todo", {"update": 3}),
        ("todo", {"update": [{"id": 3}]}),
        ("todo", {"update": [{"status": "done"}]}),
        ("todo", {"update": [{"id": 3, "status": "started"}]}),
        ("todo", {"update": [{"id": "three", "status": "done"}]}),
        # A field that an item of update does not take.
        ("todo", {"update": [{"id": 3, "status": "done", "colour": "red"}]}),
    ],
)
async def test_a_wrong_update_changes_nothing(server: FakeServer, bad: Any) -> None:
    user = User()
    tools(server, OPEN)
    tools(server, bad)
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    assert results[-1]["isError"]
    assert "details" not in results[-1]
    assert user.seen[-2:] == [
        ("todo", "Todo 1/3 done: Fix"),
        ("info", "1. [x] Read\n2. [ ] Fix (in_progress)\n3. [ ] Test\n1/3 done: Fix"),
    ]


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        (update((9, "done")), "There is no item 9, only 1 to 3"),
        (update((3, "done"), (3, "done")), "Item 3 is there twice"),
        (
            (
                "todo",
                {"todos": DONE[1]["todos"], "update": [{"id": 1, "status": "done"}]},
            ),
            "Send either todos with the whole list, or update",
        ),
        (("todo", {}), "Send either todos with the whole list, or update"),
        (
            ("todo", {"update": [{"id": 2, "status": "done", "colour": "red"}]}),
            "changes only status, text and note",
        ),
    ],
)
async def test_an_error_says_what_to_do(
    server: FakeServer, changes: tuple[str, dict[str, Any]], said: str
) -> None:
    tools(server, OPEN)
    tools(server, changes)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
    text = text_of(results[-1])
    assert said in text
    assert "has not changed" in text


async def test_the_valid_part_of_a_wrong_update_changes_nothing_too(
    server: FakeServer,
) -> None:
    tools(server, OPEN)
    tools(server, update((2, "done"), (7, "done")))
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("Go")
        *_, last = [m for m in session.messages if m["role"] == "toolResult"]
    assert last["isError"]
    # The list is still the one that was saved.
    turns = server.requests[-1].body["messages"]
    assert json.dumps(OPEN[1]) in json.dumps(turns)
    assert json.dumps(todo(("Read", "done"), ("Fix", "done"))[1]) not in json.dumps(
        turns
    )


async def test_an_update_without_a_list_is_an_error(server: FakeServer) -> None:
    user = User()
    tools(server, update((1, "done")))
    tools(server, update())
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    assert [r["isError"] for r in results] == [True, True]
    assert "There is no todo list yet" in text_of(results[0])
    assert user.seen[-1] == ("info", "The todo list is empty.")


async def test_two_updates_in_one_reply_both_count(server: FakeServer) -> None:
    user = User()
    tools(server, SEVEN)
    tools(
        server,
        update((3, "done")),
        update((4, "in_progress"), (7, "blocked")),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    expected = todo(
        ("Read the issue", "done"),
        ("Classify the special cases", "done"),
        ("Write the test", "done"),
        ("Fix the loop", "in_progress"),
        ("Fix the reminder", "pending"),
        ("Run the suite", "pending"),
        ("Write the docs", "blocked"),
    )[1]
    assert results[-1]["isError"] is False
    assert results[-1]["details"] == expected
    # The second worked on what the first had made, and shows the numbers of the list.
    assert text_of(results[-2]).startswith(
        "3/7 done\n4. [ ] Fix the loop\n5. [ ] Fix the reminder\n"
    )
    assert text_of(results[-1]).startswith(
        "3/7 done: Fix the loop\n4. [ ] Fix the loop (in_progress)\n"
        "5. [ ] Fix the reminder\n6. [ ] Run the suite\n7. [ ] Write the docs (blocked)"
    )
    assert user.seen[-2:] == [
        ("todo", "Todo 3/7 done: Fix the loop"),
        (
            "info",
            LISTED.replace("7. [ ] Write the docs", "7. [ ] Write the docs (blocked)"),
        ),
    ]


async def test_the_updates_of_one_reply_do_not_wait_for_a_slow_call(
    server: FakeServer,
) -> None:
    ends: list[str] = []

    def watch(pi: ExtensionAPI) -> None:
        @pi.on("tool_execution_end")
        def _(event: ToolExecutionEnd, __: ExtensionContext) -> None:
            ends.append(event["toolName"])

    user = User()
    tools(server, SEVEN)
    tools(
        server,
        ("bash", {"command": "sleep 1"}),
        update((3, "done")),
        update((4, "in_progress")),
    )
    says(server, "Ok")
    async with await started(watch, ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    # Both todo calls ended before bash did, so the tool is not sequential.
    assert ends.index("bash") == len(ends) - 1
    assert results[-1]["details"] == AFTER[1]
    assert user.seen[-1] == ("info", LISTED)


async def test_an_update_after_a_new_list_in_one_reply_applies_to_it(
    server: FakeServer,
) -> None:
    user = User()
    tools(server, OPEN)
    tools(
        server,
        todo(("A", "done"), ("B", "pending"), ("C", "pending")),
        update((2, "in_progress")),
    )
    says(server, "Ok")
    async with await started(ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    assert (
        results[-1]["details"]
        == todo(("A", "done"), ("B", "in_progress"), ("C", "pending"))[1]
    )
    assert user.seen[-2:] == [
        ("todo", "Todo 1/3 done: B"),
        ("info", "1. [x] A\n2. [ ] B (in_progress)\n3. [ ] C\n1/3 done: B"),
    ]


async def test_an_update_after_a_blocked_call_in_the_same_reply_goes_on(
    server: FakeServer,
) -> None:
    def gate(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def _(event: ToolCallEvent, _: ExtensionContext) -> ToolCallDecision | None:
            return {"block": True} if event["toolCallId"] == "toolu_10" else None

    user = User()
    tools(server, SEVEN)
    server.reply(
        *anthropic_tools(
            update((3, "done")),
            update((3, "done"), (4, "in_progress")),
            first_id=10,
        )
    )
    says(server, "Ok")
    async with await started(gate, ui=user) as session:
        await session.prompt("Go")
        results = [m for m in session.messages if m["role"] == "toolResult"]
        await session.prompt("/todos")
    # The first call of the second reply is blocked; the second goes on from the list
    # that was saved, where 3 is still pending, so it can set 3 and 4.
    assert [r["isError"] for r in results[1:]] == [True, False]
    assert user.seen[-1] == ("info", LISTED)


async def test_an_update_in_the_next_turn_starts_from_what_was_saved(
    server: FakeServer,
) -> None:
    """The first call was blocked, made an error or given another list when saved."""

    def block(pi: ExtensionAPI) -> None:
        @pi.on("tool_call")
        def _(event: ToolCallEvent, _: ExtensionContext) -> ToolCallDecision | None:
            if event["toolCallId"] == "toolu_0":
                return {"block": True, "reason": "Not this time"}
            return None

    def fail(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def _(event: ToolResultEvent, __: ExtensionContext) -> ToolResultPatch | None:
            if event["toolCallId"] == "toolu_0":
                return {"isError": True, "content": [{"type": "text", "text": "Lost"}]}
            return None

    def replace(pi: ExtensionAPI) -> None:
        @pi.on("tool_result")
        def _(event: ToolResultEvent, __: ExtensionContext) -> ToolResultPatch | None:
            if event["toolCallId"] == "toolu_0":
                return {"details": todo(("Other", "pending"))[1]}
            return None

    for other, listed in (
        (block, "The todo list is empty."),
        (fail, "The todo list is empty."),
        (replace, "1. [ ] Other (in_progress)\n0/1 done: Other"),
    ):
        user = User()
        tools(server, OPEN)
        says(server, "Ok")
        server.reply(*anthropic_tools(update((1, "in_progress")), first_id=10))
        says(server, "Ok")
        async with await started(other, ui=user) as session:
            await session.prompt("Go")
            await session.prompt("Go")
            results = [m for m in session.messages if m["role"] == "toolResult"]
            await session.prompt("/todos")
        first, second = results
        # Not what the tool had computed: the first call counts only as it was saved.
        assert first["isError"] is (other is not replace)
        assert second["isError"] is (other is not replace)
        if other is replace:
            assert second["details"] == todo(("Other", "in_progress"))[1]
        else:
            assert "There is no todo list yet" in text_of(second)
        assert user.seen[-1] == ("info", listed)


async def test_continue_and_fork_go_on_with_update(server: FakeServer) -> None:
    tools(server, OPEN)
    says(server, "Ok?", "Sure?")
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
    # Continued, forked after the list, and forked from the end.
    for file in (path, fork_session(path, second), fork_session(path)):
        user = User()
        tools(server, update((1, "done"), (3, "in_progress")))
        says(server, "Ok")
        async with await started(session_file=file, ui=user) as session:
            await session.prompt("Second")
            await session.prompt("/todos")
        result = [m for m in session.messages if m["role"] == "toolResult"][-1]
        assert (
            result["details"]
            == todo(("Read", "done"), ("Fix", "in_progress"), ("Test", "in_progress"))[
                1
            ]
        )
        assert user.seen[-2:] == [
            ("todo", "Todo 1/3 done: Fix"),
            (
                "info",
                "1. [x] Read\n2. [ ] Fix (in_progress)\n3. [ ] Test (in_progress)\n1/3 done: Fix",
            ),
        ]


async def test_a_session_of_an_older_version_goes_on_with_update(
    server: FakeServer,
) -> None:
    """0.3.0 wrote the list in the same form, so nothing in the file says the version."""
    user = User()
    tools(server, OPEN)
    says(server, "Ok")
    async with await started() as session:
        await session.prompt("First")
        path = session.session_file
    assert path
    lines = path.read_text("utf-8").splitlines()
    # What 0.3.0 told the model: the whole list again.
    old = json.dumps(
        [
            {
                "type": "text",
                "text": "[x] Read\n[ ] Fix (in_progress)\n[ ] Test\n1/3 done",
            }
        ],
        separators=(",", ":"),
    )
    short = json.dumps(
        [{"type": "text", "text": "1/3 done: Fix"}], separators=(",", ":")
    )
    written = [line.replace(short, old) for line in lines]
    assert written != lines
    copy = path.with_name("old.jsonl")
    copy.write_text("\n".join(written) + "\n", "utf-8")
    tools(server, update((3, "done"), (1, "pending")))
    says(server, "Ok")
    async with await started(session_file=copy, ui=user) as session:
        await session.prompt("Second")
        await session.prompt("/todos")
    result = [m for m in session.messages if m["role"] == "toolResult"][-1]
    assert (
        result["details"]
        == todo(("Read", "pending"), ("Fix", "in_progress"), ("Test", "done"))[1]
    )
    assert user.seen[-1] == (
        "info",
        "1. [ ] Read\n2. [ ] Fix (in_progress)\n3. [x] Test\n1/3 done: Fix",
    )


async def test_numbers_skip_the_done_items_in_reminders_and_notes(
    server: FakeServer, tmp_path: Path
) -> None:
    items = todo(
        ("Read", "done"),
        ("Fix", "pending"),
        ("Type", "done"),
        ("Ask", "blocked"),
    )
    tools(server, items)
    tools(server, update((4, "in_progress")))
    says(server, "Which one?", "Summary", "Sure?")
    async with await started(session_file=history(tmp_path)) as session:
        await session.prompt("Go")
        await session.compact()
        await session.prompt("Fix")
        assert reminders(session.messages) == [COMPACTED]
    result = [m for m in session.messages if m["role"] == "toolResult"][-1]
    assert text_of(result) == "2/4 done: Ask\n2. [ ] Fix\n4. [ ] Ask (in_progress)"
    assert (
        result["details"]
        == todo(
            ("Read", "done"),
            ("Fix", "pending"),
            ("Type", "done"),
            ("Ask", "in_progress"),
        )[1]
    )
    *_, note, prompt = [text for _, *texts in conversation(server) for text in texts]
    assert "2. [ ] Fix\n4. [ ] Ask (in_progress)" in note
    assert "Read" not in note
    assert prompt == "Fix"


async def test_a_reminder_names_the_numbers_of_the_whole_list(
    server: FakeServer,
) -> None:
    items = todo(
        ("Read", "done"), ("Fix", "pending"), ("Type", "done"), ("Test", "pending")
    )
    tools(server, items)
    tools(server, *[EDIT] * 12)
    says(server, "Ok?")
    async with await started() as session:
        await session.prompt("Go")
        assert reminders(session.messages) == [STALE]
        # The model uses such a number, and it is that of the whole list.
        tools(server, update((4, "in_progress")))
        says(server, "Ok")
        await session.prompt("Go on")
    (sent, *_) = [m for m in session.messages if m["role"] == "custom"]
    assert "2. [ ] Fix\n4. [ ] Test" in text_of(sent)
    result = [m for m in session.messages if m["role"] == "toolResult"][-1]
    assert (
        result["details"]
        == todo(
            ("Read", "done"),
            ("Fix", "pending"),
            ("Type", "done"),
            ("Test", "in_progress"),
        )[1]
    )


# The command


def test_print_mode_shows_the_short_results_in_the_session(server: FakeServer) -> None:
    tools(server, SEVEN)
    tools(server, update((3, "done"), (4, "in_progress")))
    tools(
        server,
        ("bash", {"command": "sleep 1"}),
        update((5, "done")),
        update((7, "blocked")),
    )
    tools(server, update((9, "done")))
    says(server, "Which one next?")
    result = run("-e", NAME, "-p", "Go")
    assert (result.returncode, result.stdout, result.stderr) == (
        0,
        "Which one next?\n",
        "",
    )
    latest = latest_session()
    assert latest
    results = [
        entry["message"]
        for entry in entries(latest.path)
        if entry.get("message", {}).get("role") == "toolResult"
    ]
    assert [r["isError"] for r in results] == [False, False, False, False, False, True]
    assert results[0]["content"] == [{"type": "text", "text": "2/7 done"}]
    assert text_of(results[1]).startswith("3/7 done: Fix the loop\n4. [ ] Fix")
    # Both updates of the third reply count, in the last details that was saved.
    assert (
        results[-2]["details"]
        == todo(
            ("Read the issue", "done"),
            ("Classify the special cases", "done"),
            ("Write the test", "done"),
            ("Fix the loop", "in_progress"),
            ("Fix the reminder", "done"),
            ("Run the suite", "pending"),
            ("Write the docs", "blocked"),
        )[1]
    )
    assert "only 1 to 7" in text_of(results[-1])
    assert results[-1].get("details") is None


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
        # The result of the tool has only the progress; the list is in /todos.
        assert "1/2 done" in text
        assert "[x] Read red" not in text
        assert "Todo 1/2 done: Fix? it" in text
        window.send("/todos")
        window.wait(lambda text: text.count("[x] Read red") == 1)
        assert "1. [x] Read red" in window.text
        assert "2. [ ] Fix? it (in_progress)" in window.text
        window.send("/reload")
        window.wait("Loaded")
        window.wait("Todo 1/2 done: Fix? it")


def test_two_updates_in_a_conversation(server: FakeServer) -> None:
    tools(server, SEVEN)
    tools(
        server,
        ("bash", {"command": "sleep 1"}),
        update((3, "done")),
        update((4, "in_progress"), (7, "blocked")),
    )
    says(server, "Which one?")
    with opened("-e", NAME) as window:
        # The whole list must fit on the screen.
        window.resize(100, 60)
        window.send("Go")
        window.wait("Which one?")
        text = window.wait_until_idle()
        # The calls of the reply did not wait for bash, and both count.
        assert text.index('[{"id": 4') < text.index("bash sleep 1")
        assert "Todo 3/7 done: Fix the loop" in text
        window.send("/todos")
        # Once in the result of the tool, and once from the command.
        window.wait(lambda text: text.count("7. [ ] Write the docs (blocked)") == 2)
        assert "3. [x] Write the test" in window.text
        assert "4. [ ] Fix the loop (in_progress)" in window.text
        assert "3/7 done: Fix the loop" in window.text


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
