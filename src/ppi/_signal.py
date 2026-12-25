"""Tells tools and extensions that the user wants them to stop."""

import asyncio
from collections.abc import Callable


class CancelSignal:
    """Tells a tool or a handler to stop. Code in threads can check `cancelled`.

    Only ppi sets it, once, when the user interrupts the run. An extension can make one
    of its own and `set()` it to stop what runs with it, such as a command of `exec`.
    """

    def __init__(self, on_set: Callable[[], None] = lambda: None) -> None:
        self._on_set = on_set
        self._event = asyncio.Event()
        self._ended = asyncio.Event()
        """Set also when the run is simply over. No dialog waits after that."""

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()

    def set(self) -> None:
        """Stop what waits for this signal. It stays set, and nobody unsets it."""
        if not self._event.is_set():
            self._event.set()
            self._on_set()
        self._end()

    def _set(self) -> None:
        # The name ppi itself uses, for the signal of a run.
        self.set()

    def _end(self) -> None:
        self._ended.set()
