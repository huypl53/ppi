"""Tells tools and extensions that the user wants them to stop."""

import asyncio


class CancelSignal:
    """Set once, when a run is cancelled. Code in threads can check `cancelled`."""

    def __init__(self) -> None:
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    async def wait(self) -> None:
        await self._event.wait()

    def set(self) -> None:
        self._event.set()
