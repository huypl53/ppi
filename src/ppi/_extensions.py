"""Loads extensions, keeps what they register, and calls their event handlers."""

import asyncio
import itertools
import os
import sys
from collections.abc import Awaitable, Callable
from importlib.machinery import SourceFileLoader
from importlib.metadata import EntryPoint
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path
from typing import Any, Literal, overload

from pydantic import TypeAdapter

from ppi._contract import (
    ExtensionContext,
    RegisteredTool,
    ToolError,
    ToolFunction,
    call,
    define_tool,
    json_copy,
)
from ppi._types import (
    ExtensionError,
    ToolCallDecision,
    ToolCallEvent,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolResultEvent,
    ToolResultPatch,
)

type Handler[E, R] = Callable[[E, ExtensionContext], Awaitable[R | None] | R | None]
type Extension = Callable[["ExtensionAPI"], Awaitable[None] | None]
type _ToolExecutionEvent = ToolExecutionStart | ToolExecutionUpdate | ToolExecutionEnd

EVENTS = (
    "tool_call",
    "tool_result",
    "tool_execution_start",
    "tool_execution_update",
    "tool_execution_end",
)

_DECISION = TypeAdapter(ToolCallDecision | None)
_PATCH = TypeAdapter(ToolResultPatch | None)
_modules = itertools.count(1)


class ExtensionAPI:
    """What the `extension` function of an extension receives.

    Each session calls the function again, so keep the state of an extension inside of
    it, and not in the module.
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._tools: dict[str, RegisteredTool] = {}
        self._handlers: dict[str, list[Handler[Any, Any]]] = {}

    @overload
    def register_tool[F: ToolFunction](
        self,
        function: F,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> F: ...

    @overload
    def register_tool[F: ToolFunction](
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> Callable[[F], F]: ...

    def register_tool(
        self,
        function: ToolFunction | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        parameters: dict[str, Any] | None = None,
        prompt_snippet: str = "",
        prompt_guidelines: list[str] | tuple[str, ...] = (),
        sequential: bool = False,
    ) -> object:
        """Let the model call a function. Use it as a decorator or as a method.

        The name, the description and the parameters come from the function's name,
        docstring and type hints. Pydantic's `Annotated[str, Field(description=...)]`
        describes one argument. A parameter of the type `ToolContext` receives the
        context and is hidden from the model.

        With `parameters`, a JSON Schema, the function is called with the arguments as
        one dictionary, and the context.

        It returns a string, a `ToolResult`, or None. To report a failure it raises an
        exception, whose text the model gets as an error. A function that is not async runs in a thread.

        `prompt_snippet` is the tool's line in the list of tools in the system prompt, and
        `prompt_guidelines` are added to the rules there. With `sequential`, no other call
        of the same reply runs at the same time.

        A tool can be registered at any time. The model sees it from the next request on.
        Types must be defined at module level and imported at run time.
        """

        def register[F: ToolFunction](function: F) -> F:
            tool = define_tool(
                function,
                name=name,
                description=description,
                parameters=parameters,
                prompt_snippet=prompt_snippet,
                prompt_guidelines=prompt_guidelines,
                sequential=sequential,
            )
            self._tools[tool.declaration["name"]] = tool
            return function

        return register if function is None else register(function)

    @overload
    def on(
        self, event: Literal["tool_call"], /
    ) -> Callable[
        [Handler[ToolCallEvent, ToolCallDecision]],
        Handler[ToolCallEvent, ToolCallDecision],
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_result"], /
    ) -> Callable[
        [Handler[ToolResultEvent, ToolResultPatch]],
        Handler[ToolResultEvent, ToolResultPatch],
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_start"], /
    ) -> Callable[
        [Handler[ToolExecutionStart, None]], Handler[ToolExecutionStart, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_update"], /
    ) -> Callable[
        [Handler[ToolExecutionUpdate, None]], Handler[ToolExecutionUpdate, None]
    ]: ...

    @overload
    def on(
        self, event: Literal["tool_execution_end"], /
    ) -> Callable[
        [Handler[ToolExecutionEnd, None]], Handler[ToolExecutionEnd, None]
    ]: ...

    def on(self, event: str, /) -> Callable[[Handler[Any, Any]], Handler[Any, Any]]:
        """Decorate a function to be called with every such event and the context.

        Handlers run one after another, in the order in which extensions were loaded. One
        that is not async runs on the event loop, so it must be quick.

        - `tool_call`: before a tool runs. Change `event["input"]`, or block the call by
          returning `{"block": True, "reason": "..."}`. An error in the handler blocks it.
          The input includes the defaults of the function's own arguments, if JSON can
          hold them. It lacks a `default_factory`, the defaults inside of a nested model,
          and what a tool with `parameters` does about arguments that are left out.
        - `tool_result`: after a tool has run. Return the fields to replace, such as
          `{"content": [...]}`. If the handler fails or is
          interrupted, the model gets the original result.
        - `tool_execution_start`, `tool_execution_update`, `tool_execution_end`: only
          for information.
        """
        if event not in EVENTS:
            raise ValueError(
                f'There is no event "{event}". The events are: {", ".join(EVENTS)}'
            )

        def register(handler: Handler[Any, Any]) -> Handler[Any, Any]:
            if not callable(handler):
                raise TypeError(f'on("{event}") needs a function, not {handler!r}')
            self._handlers.setdefault(event, []).append(handler)
            return handler

        return register


class ExtensionHost:
    def __init__(self, report: Callable[[ExtensionError], None]) -> None:
        self._report = report
        self._loaded: list[ExtensionAPI] = []

    async def load(
        self, source: str | os.PathLike[str] | EntryPoint | Extension
    ) -> None:
        """Add one extension, or report why that is not possible and add nothing."""
        if isinstance(source, str | os.PathLike):
            name = os.fspath(source)
        elif isinstance(source, EntryPoint):
            package = f"{source.dist.name}:" if source.dist else ""
            name = f"{package}{source.name}"
        else:
            module = getattr(source, "__module__", "")
            name = f"{module}.{getattr(source, '__qualname__', repr(source))}"
        api = ExtensionAPI(name)
        try:
            if isinstance(source, str | os.PathLike):
                source = await _call(_from_file, name)
            elif isinstance(source, EntryPoint):
                source = await _call(source.load)
            await _call(source, api)
        except Exception as error:  # noqa: BLE001, one extension must not stop the agent
            self._report(ExtensionError(name, None, error))
        else:
            self._loaded.append(api)

    def tools(self) -> dict[str, RegisteredTool]:
        """The first extension to register a name wins."""
        tools: dict[str, RegisteredTool] = {}
        for api in self._loaded:
            for name, tool in list(api._tools.items()):
                tools.setdefault(name, tool)
        return tools

    async def notify(
        self,
        event: _ToolExecutionEvent,
        ctx: ExtensionContext,
        is_wanted: Callable[[], bool],
    ) -> None:
        for api, handler in self._handlers(event["type"]):
            if not is_wanted():
                return
            try:
                await _call(handler, json_copy(event), ctx)
            except Exception as error:  # noqa: BLE001
                self._report(ExtensionError(api._name, event["type"], error))

    async def before_call(
        self,
        tool: RegisteredTool,
        call_id: str,
        arguments: dict[str, object],
        ctx: ExtensionContext,
    ) -> dict[str, object]:
        """The arguments to run the tool with. Raises ToolError if it must not run."""
        for api, handler in self._handlers("tool_call"):
            if ctx.signal.cancelled:
                break
            event: ToolCallEvent = {
                "type": "tool_call",
                "toolCallId": call_id,
                "toolName": tool.declaration["name"],
                "input": arguments,
            }
            try:
                decision = _DECISION.validate_python(await _call(handler, event, ctx))
                blocked = bool(decision and decision["block"])
                if not blocked:
                    # Checked after each handler, so that the next one, which may be a
                    # permission gate, sees exactly what would run.
                    arguments = tool.check(event["input"])
            except Exception as error:  # noqa: BLE001
                self._report(ExtensionError(api._name, "tool_call", error))
                # Without its text, which can hold secrets.
                raise ToolError(
                    f'The call was blocked, because the extension "{api._name}" failed '
                    f"while it checked the call ({type(error).__name__})."
                ) from error
            if decision and blocked:
                raise ToolError(decision.get("reason") or "Tool execution was blocked")
        if ctx.signal.cancelled:
            raise ToolError("Operation aborted")
        return arguments

    async def after_call(
        self,
        event: ToolResultEvent,
        ctx: ExtensionContext,
        is_wanted: Callable[[], bool],
    ) -> ToolResultEvent:
        """The event with what the handlers replaced in it."""
        for api, handler in self._handlers("tool_result"):
            if not is_wanted():
                break
            try:
                patch = _PATCH.validate_python(
                    await _call(handler, json_copy(event), ctx)
                )
                if patch:
                    event = {**event, **json_copy(patch)}
            except Exception as error:  # noqa: BLE001
                self._report(ExtensionError(api._name, "tool_result", error))
        return event

    def _handlers(self, event: str) -> list[tuple[ExtensionAPI, Handler[Any, Any]]]:
        return [
            (api, handler)
            for api in self._loaded
            for handler in api._handlers.get(event, ())
        ]


async def _call[**P, T](
    function: Callable[P, Awaitable[T] | T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Like `call`, but raises a cancellation that the function swallowed."""
    task = asyncio.current_task()
    before = task.cancelling() if task else 0
    try:
        return await call(function, *args, **kwargs)
    finally:
        if task and task.cancelling() > before:
            # A bare `except:` is enough for that.
            raise asyncio.CancelledError


def _from_file(name: str) -> Extension:
    # shortcut: the file cannot import modules that lie next to it, give each extension
    # its own import path when extension directories are loaded (ticket 14).
    path = Path(name).expanduser()
    # Compiled here, because an import would leave a `__pycache__` next to the file and
    # trust an outdated one. Each load is a new module, with its own state.
    loader = SourceFileLoader(f"ppi_extension_{next(_modules)}", str(path.absolute()))
    spec = spec_from_loader(loader.name, loader)
    assert spec
    module = module_from_spec(spec)
    code = compile(path.read_bytes(), name, "exec")
    # Dataclasses, among others, look up their module there.
    sys.modules[module.__name__] = module
    try:
        exec(code, vars(module))
        extension = getattr(module, "extension", None)
        if not callable(extension):
            raise TypeError(
                "it has no function named `extension`. Define one that takes the "
                "ExtensionAPI."
            )
    except BaseException:
        del sys.modules[module.__name__]
        raise
    return extension
