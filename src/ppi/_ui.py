"""How extensions reach the user, whoever shows it."""

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, get_args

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

    All answers come through `_ask`, so the audit (ticket 18) can record them there.
    """

    def __init__(
        self,
        user: UserInterface | None,
        signal: CancelSignal,
        turn: asyncio.Lock,
        statuses: set[str],
        is_replaced: Callable[[], bool],
    ) -> None:
        """`turn` is held while a dialog is open. All contexts of a session share it.

        They also share `statuses`, the keys of those in view. Nothing is shown any more
        once a reload has replaced the extension.
        """
        self._user = user or UserInterface()
        self._has_user = user is not None
        self._signal = signal
        self._turn = turn
        self._statuses = statuses
        self._is_replaced = is_replaced
        self._loop = asyncio.get_running_loop()

    def notify(self, message: str, type: NoticeType = "info") -> None:
        if type not in get_args(NoticeType):
            raise ValueError(
                f'The type of a message is "info", "warning" or "error", not {type!r}'
            )
        self._tell(self._user.notify, _text(message, "The message"), type)

    def set_status(self, key: str, text: str | None) -> None:
        if text is not None:
            _text(text, "The status")
        self._tell(self._keep_status, _text(key, "The key"), text)

    def _keep_status(self, key: str, text: str | None) -> None:
        (self._statuses.discard if text is None else self._statuses.add)(key)
        self._user.set_status(key, text)

    async def select(self, title: str, options: Sequence[str]) -> str | None:
        _text(title, "The title")
        if isinstance(options, str) or not options:
            raise ValueError("select needs a list with at least one option")
        options = [_text(option, "An option") for option in options]
        answer = await self._ask(lambda: self._user.select(title, options))
        if answer is not None and answer not in options:
            raise ValueError(f"The answer {answer!r} is none of the options")
        return answer

    async def confirm(self, title: str, message: str = "") -> bool | None:
        _text(title, "The title")
        _text(message, "The message")
        answer = await self._ask(lambda: self._user.confirm(title, message))
        if answer is not None and not isinstance(answer, bool):
            raise TypeError(f"The answer must be True, False or None, not {answer!r}")
        return answer

    async def input(self, title: str, placeholder: str = "") -> str | None:
        _text(title, "The title")
        _text(placeholder, "The placeholder")
        answer = await self._ask(lambda: self._user.input(title, placeholder))
        return None if answer is None else _text(answer, "The answer")

    def _tell[*P](self, function: Callable[[*P], None], *args: *P) -> None:
        try:
            is_here = asyncio.get_running_loop() is self._loop
        except RuntimeError:
            is_here = False

        def tell() -> None:
            if not self._is_replaced():
                function(*args)

        if is_here:
            tell()
        else:
            # Tools that are not async call this from their own thread.
            self._loop.call_soon_threadsafe(tell)

    async def _ask[T](self, question: Callable[[], Awaitable[T | None]]) -> T | None:
        if asyncio.get_running_loop() is not self._loop:
            raise PpiError(
                "An extension opened a dialog in another thread, which is also where a "
                "tool runs that is not async. Make the tool async."
            )
        if not self._has_user or self._signal._ended.is_set():
            # An extension that asks until it gets an answer must not block the event loop.
            await asyncio.sleep(0)
            return None

        async def ask() -> T | None:
            async with self._turn:
                # It can have ended while this waited.
                return None if self._signal._ended.is_set() else await question()

        asking = asyncio.create_task(ask())
        ended = asyncio.create_task(self._signal._ended.wait())
        try:
            await asyncio.wait([asking, ended], return_when=asyncio.FIRST_COMPLETED)
            return asking.result() if asking.done() else None
        finally:
            asking.cancel()
            ended.cancel()


def _text(value: str, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a string, not {value!r}")
    return value
