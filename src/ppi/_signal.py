"""Tells tools and extensions that the user wants them to stop."""

import asyncio


class CancelSignal:
    """Tells a tool or a handler to stop. Code in threads can check `cancelled`.

    Only ppi sets it, once, when the user interrupts the run.
    """

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()

    def _set(self) -> None:
        self._event.set()
