"""How extensions reach the user, whoever shows it."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, get_args

from ppi import _audit
from ppi._signal import CancelSignal
from ppi._types import PpiError

NoticeType = Literal["info", "warning", "error"]


class UserInterface:
    """What an extension can show and ask the user.

    An extension gets one as `ctx.ui`. An application makes its own: it overrides the
    methods that it supports, and passes an instance to `create_agent_session(ui=...)`.
    The others do nothing, and give no answer.

    No answer is None, and never a "no": there is no user, the user closed the dialog, or
    the run ended meanwhile. A permission gate must allow only what was approved:

        if await ctx.ui.confirm("Run it?", command) is not True:
            return {"block": True, "reason": "The user did not approve it."}

    A dialog is cancelled when nobody needs its answer any more. It must end then: one
    that goes on after `asyncio.CancelledError` keeps all later ones waiting.
    """

    has_user: bool = True
    """Whether somebody is there to answer. Set it to False if not: `ctx.has_ui` is then
    false and no dialog is opened. `notify` still gets what a command reports, and the
    warnings and errors of others. Their other messages are for somebody who watches."""

    def notify(self, message: str, type: NoticeType = "info") -> None:
        """Show a message. It does not wait for the user."""

    def set_status(self, key: str, text: str | None) -> None:
        """Keep a short text in view until it is replaced, or taken away with None.

        The key tells it apart from those of other extensions.
        """

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        """Let the user choose, and return the chosen option."""
        return None

    async def confirm(self, title: str, message: str = "") -> bool | None:
        """Ask a question that is answered with yes or no."""
        return None

    async def input(self, title: str, placeholder: str = "") -> str | None:
        """Ask for a line of text, which can be empty. The placeholder is an example."""
        return None


class ExtensionUI(UserInterface):
    """Passes on to the user what extensions want, one dialog at a time.

    All answers come through `_ask`, which records them.
    """

    def __init__(
        self,
        user: UserInterface | None,
        signal: CancelSignal,
        turn: asyncio.Lock,
        statuses: set[str] | None,
        is_replaced: Callable[[], bool],
        record: Callable[..., bool],
        can_redact_results: Callable[[], bool],
    ) -> None:
        """`turn` is held while a dialog is open. All contexts of a session share it.

        They also share `statuses`, the keys of those in view. It is None in a child
        session, whose user interface can be that of its parent: its texts would replace
        those of the parent, which has the same extensions. Nothing is shown any more once
        a reload has replaced the extension.

        `record` gets the kind and the fields of an entry for the audit, and returns
        whether it was recorded. `can_redact_results` tells whether an extension may take
        something out of what a tool returns.
        """
        self._user = user or UserInterface()
        self.has_user = user is not None and user.has_user
        self._signal = signal
        self._turn = turn
        self._statuses = statuses
        self._is_replaced = is_replaced
        self._record = record
        self._can_redact_results = can_redact_results
        self._unasked: list[object] = []
        """The questions that nobody could see, to record each one once."""
        self._loop = asyncio.get_running_loop()

    def notify(self, message: str, type: NoticeType = "info") -> None:
        if type not in get_args(NoticeType):
            raise ValueError(
                f'The type of a message is "info", "warning" or "error", not {type!r}'
            )
        _text(message, "The message")
        who = _audit.actor()
        # The user has started the command, and waits for what it says. Without an actor,
        # a child session passes on what it has already let through.
        if self.has_user or type != "info" or not who or "command" in who:
            self._tell(self._user.notify, message, type)

    def set_status(self, key: str, text: str | None) -> None:
        if text is not None:
            _text(text, "The status")
        self._tell(self._keep_status, _text(key, "The key"), text)

    def _keep_status(self, key: str, text: str | None) -> None:
        if self._statuses is None:
            return
        (self._statuses.discard if text is None else self._statuses.add)(key)
        self._user.set_status(key, text)

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        _text(title, "The title")
        if isinstance(options, str) or not options:
            raise ValueError("select needs a list with at least one option")
        options = [_text(option, "An option") for option in options]

        async def ask() -> str | None:
            answer = await self._user.select(title, options)
            if answer is not None and answer not in options:
                raise ValueError(f"The answer {answer!r} is none of the options")
            return answer

        return await self._ask(ask, "select", title=title, options=options)

    async def confirm(self, title: str, message: str = "") -> bool | None:
        _text(title, "The title")
        _text(message, "The message")

        async def ask() -> bool | None:
            answer = await self._user.confirm(title, message)
            if answer is not None and not isinstance(answer, bool):
                raise TypeError(
                    f"The answer must be True, False or None, not {answer!r}"
                )
            return answer

        return await self._ask(ask, "confirm", title=title, message=message)

    async def input(self, title: str, placeholder: str = "") -> str | None:
        _text(title, "The title")
        _text(placeholder, "The placeholder")

        async def ask() -> str | None:
            answer = await self._user.input(title, placeholder)
            return None if answer is None else _text(answer, "The answer")

        return await self._ask(ask, "input", title=title, placeholder=placeholder)

    def _tell[*P](self, function: Callable[[*P], None], *args: *P) -> None:
        try:
            is_here = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            is_here = False

        def tell() -> None:
            if not self._is_replaced():
                # As with a dialog. It can also be the interface of a parent session.
                with _audit.acting({}):
                    function(*args)

        if is_here:
            tell()
        else:
            # Tools that are not async call this from their own thread.
            self._loop.call_soon_threadsafe(tell)

    async def _ask[T: bool | str](
        self,
        question: Callable[[], Awaitable[T | None]],
        dialog: str,
        **asked: str | list[str],
    ) -> T | None:
        if asyncio.get_running_loop() is not self._loop:
            raise PpiError(
                "An extension opened a dialog in another thread, which is also where a "
                "tool runs that is not async. Make the tool async."
            )

        def may_quote() -> bool:
            return _audit.may_quote(can_redact_results=self._can_redact_results())

        shown_for = None if _audit.actor() else _audit.outcomes.get()
        """If a child session asks through us. It records the dialog itself, and it alone
        knows what must not be quoted."""
        seen: list[str] = []

        def note(outcome: str, **more: object) -> bool:
            if shown_for is not None:
                shown_for.append(outcome)
                return True
            texts = asked if may_quote() else {"isTextOmitted": True}
            return self._record(
                "dialog", dialog=dialog, **texts, outcome=outcome, **more
            )

        if not self.has_user or self._signal._ended.is_set():
            if (unseen := (_audit.actor(), dialog, asked)) not in self._unasked:
                self._unasked.append(unseen)
                note("ended" if self.has_user else "no_user")
            # An extension that asks until it gets an answer must not block the event loop.
            await asyncio.sleep(0)
            return None

        async def ask() -> T | None:
            _audit.outcomes.set(seen)
            async with self._turn:
                # It can have ended while this waited.
                return None if self._signal._ended.is_set() else await question()

        # What the user does there, such as to stop the run, is not done by the extension.
        with _audit.acting({}):
            asking = asyncio.create_task(ask())
        ended = asyncio.create_task(self._signal._ended.wait())
        try:
            await asyncio.wait([asking, ended], return_when=asyncio.FIRST_COMPLETED)
            answer = asking.result() if asking.done() else None
        except asyncio.CancelledError:
            note("ended" if self._signal._ended.is_set() else "withdrawn")
            raise
        except Exception as error:
            note("failed", error=type(error).__name__)
            raise
        finally:
            asking.cancel()
            ended.cancel()
        if answer is None:
            is_over = self._signal._ended.is_set()
            note("ended" if is_over else seen[-1] if seen else "dismissed")
            return None
        given: dict[str, object] = {}
        if isinstance(answer, bool) or may_quote():
            given = {"answer": answer}
        elif dialog == "select":
            given = {"choice": asked["options"].index(str(answer)) + 1}
        # Nothing may happen because of an approval that is not in the session.
        return answer if note("answered", **given) else None


def _text(value: str, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, not {value!r}")
    return value
