"""The contract between tools and the agent, the same for built-in and extension tools."""

import asyncio
import concurrent.futures
import contextvars
import functools
import inspect
import json
import re
import threading
import typing
from collections.abc import Awaitable, Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import jsonschema
from pydantic import PydanticUserError, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import PydanticSerializationError
from referencing import Registry

from ppi._models import Model
from ppi._session_file import ReadonlySession
from ppi._signal import CancelSignal
from ppi._types import (
    CompactionResult,
    ContextUsage,
    PpiError,
    Tool,
    ToolResult,
    describe,
)
from ppi._ui import UserInterface

if TYPE_CHECKING:
    from ppi._providers import ModelRegistry

MAX_ERRORS = 10


class Compact(typing.Protocol):
    def __call__(
        self,
        custom_instructions: str | None = None,
        *,
        on_complete: Callable[[CompactionResult], object] | None = None,
        on_error: Callable[[PpiError], object] | None = None,
    ) -> None: ...


@dataclass(frozen=True)
class ExtensionContext:
    """What a handler or a tool can know about the session it runs in.

    Only ppi creates contexts. Later versions may add fields.
    """

    cwd: str
    model: Model
    """The model that the next request uses."""
    models: "ModelRegistry"
    """To look up models, and to ask one something yourself."""
    session: ReadonlySession
    """For what the extension saved with `append_entry`, among others."""
    signal: CancelSignal
    """Set when the user interrupts. There is always one: outside a run it is not set.

    Return soon after that. What still runs two seconds later is cancelled.
    """
    abort: Callable[[], None]
    """Stop the run as the user can. It returns at once, and does not wait for the end.

    It works in threads too. Once the run is over, it does nothing. In a command, it stops
    whatever run there is.
    """
    compact: Compact
    """Summarize the older part of the conversation, like `AgentSession.compact()`.

    It returns at once. As in pi, it first stops the run, and the agent does not go on by
    itself: to make it, call `send_user_message` in `on_complete`, which gets the result.
    `on_error` gets the reason if the conversation stays as it is. Both may be `async`,
    but must not wait for the session. In `turn_end` it is better not to use this: the
    prompt then ends as aborted, also after a last answer. It works in threads too, and in `session_start`, where the session is ready once it is over.
    """
    ui: UserInterface
    """Shows messages to the user, and asks questions. Read there about "no answer".

    One dialog is open at a time, and the others wait. None of them outlives the run or
    command that the context belongs to. Leave `asyncio.timeout()` to close one earlier.
    """
    has_ui: bool
    """Whether a user is present. If not, as with `ppi -p`, dialogs give no answer."""
    is_project_trusted: bool
    """Whether the user has approved the project, also if only for this run.

    Check it before you use files of the project that can do harm. It is also False if
    nobody was asked, because the project has nothing that ppi itself would load.
    """
    _context_usage: Callable[[], ContextUsage]

    @property
    def context_usage(self) -> ContextUsage:
        """How full the context is now, like `AgentSession.context_usage`."""
        return self._context_usage()


@dataclass(frozen=True)
class CommandContext(ExtensionContext):
    """What a command gets besides its arguments.

    Only ppi creates contexts. Later versions may add fields.
    """

    reload: Callable[[], Awaitable[None]]
    """Load the settings, extensions and texts for the model again, like `AgentSession.reload()`.

    Return right after it: this instance of the extension has then been replaced, and its
    API no longer works. As in pi, only commands have this, because a handler or a tool
    would wait for itself.
    """


@dataclass(frozen=True)
class ToolContext(ExtensionContext):
    """What a tool gets besides its arguments.

    Only ppi creates contexts. Later versions may add fields.
    """

    call_id: str
    progress: Callable[[str | ToolResult], None]
    """Show subscribers a result so far. The model sees only the final one."""


type ToolOutput = str | ToolResult | None
type ToolFunction = Callable[..., Awaitable[ToolOutput] | ToolOutput]


class ToolError(Exception):
    """A failure whose message is the tool's result."""


@dataclass(frozen=True)
class RegisteredTool:
    declaration: Tool
    function: ToolFunction
    """Takes the arguments as one dictionary, and the context."""
    snippet: str = ""
    guidelines: tuple[str, ...] = ()
    sequential: bool = False
    convert: Callable[[dict[str, object]], object] | None = None
    """Raises if a typed function does not accept the arguments."""
    defaults: dict[str, object] = field(default_factory=dict)
    """Of a typed function, as far as its schema shows them."""
    changes_files: bool = False
    """The run waits for the built-in tools that do, so that nothing changes after it."""
    extension: str | None = None
    """The one that registered it. None for a built-in tool."""
    added: Mapping[str, str] = field(default_factory=dict)
    """The arguments that extensions have added with `extend_tool`, and by whom, as
    `ExtensionError.extension` says it. The model may send them and `tool_call` handlers
    see them, but the function of the tool does not."""

    def own(self, arguments: Mapping[str, object]) -> dict[str, object]:
        """The arguments as the function of the tool gets them."""
        return {key: value for key, value in arguments.items() if key not in self.added}

    def whose(self, argument: str) -> str:
        """Who has the argument: the extension that added it, or the one whose tool it is."""
        if by := self.added.get(argument):
            return by
        return f'the extension "{self.extension}"' if self.extension else "ppi itself"

    def check(self, arguments: dict[str, object]) -> dict[str, object]:
        """The arguments to run the tool with, and the defaults. Raises ToolError."""
        name = self.declaration["name"]
        try:
            arguments = json_copy(arguments)
        except (TypeError, ValueError, RecursionError) as error:
            raise ToolError(
                f'Validation failed for tool "{name}": the arguments do not fit in JSON: '
                f"{error}"
            ) from None
        try:
            validator = _validator(self.declaration["parameters"])
            _coerce(validator, arguments)
            given = _without(self.defaults, arguments)
            errors = [
                ".".join([*map(str, error.absolute_path)]) + f": {error.message}"
                if error.absolute_path
                else error.message
                for error in validator.iter_errors(given)
            ]
            if not errors and self.convert:
                with contained():
                    self.convert(self.own(given))
        except ValidationError as error:
            errors = problems(error)
        except RecursionError:
            raise ToolError(
                f'Validation failed for tool "{name}": the arguments are nested too deeply'
            ) from None
        # Among others, what a validator of a typed function raises.
        except Exception as error:  # noqa: BLE001
            errors = [describe(error)]
        if errors:
            listed = "\n".join(f"  - {error}" for error in errors[:MAX_ERRORS])
            raise ToolError(
                f'Validation failed for tool "{name}":\n{listed}\n\n'
                f"Received arguments:\n{json.dumps(arguments, ensure_ascii=False)}"
            )
        return json_copy(self.defaults) | given

    async def run(self, arguments: dict[str, object], ctx: ToolContext) -> ToolResult:
        """Raises ToolError with what to tell the model if the tool fails."""
        arguments = self.own(arguments)

        def start() -> Awaitable[ToolOutput | Awaitable[ToolOutput]] | ToolOutput:
            # Checked here, because `call` starts this a moment later.
            if ctx.signal.cancelled:
                raise ToolError("Operation aborted")
            if _is_async(self.function):
                return self.function(arguments, ctx)
            return _in_thread(self.function, arguments, ctx)

        try:
            # A task in between could lose the result of a change, or the message of the
            # cancel that gives it up. Only built-in tools change files this way.
            output = start() if self.changes_files else await call(start)
            if inspect.isawaitable(output):
                output = await (output if self.changes_files else call(lambda: output))
            return to_result(output)
        except ToolError:
            raise
        # Whatever goes wrong in a tool is for the model to read and work around.
        except Exception as error:  # noqa: BLE001
            raise ToolError(describe(error)) from error


def define_tool(
    function: ToolFunction,
    *,
    name: str | None,
    description: str | None,
    parameters: dict[str, Any] | None,
    prompt_snippet: str,
    prompt_guidelines: list[str] | tuple[str, ...],
    sequential: bool,
) -> RegisteredTool:
    """Raises ValueError or TypeError if a provider or the agent could not use it."""
    if not callable(function):
        raise TypeError(f"register_tool needs a function, not {function!r}")
    if parameters is None and (
        # These become routines in Python 3.14.
        isinstance(function, functools.partial) or not inspect.isroutine(function)
    ):
        raise TypeError(
            f"{function!r} has no type hints that ppi can read. Pass parameters=, or "
            "call it in a function of your own."
        )
    name = name or getattr(function, "__name__", "")
    # One bad name or schema would make the provider refuse every request.
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise ValueError(
            f'"{name}" cannot be the name of a tool. Use up to 64 letters, digits, '
            "underscores and dashes."
        )
    # Any other callable would give the documentation of its class.
    if not description and inspect.isroutine(function):
        description = inspect.getdoc(function)
    if not description:
        raise ValueError(
            f'Tool "{name}" has no description for the model. Give its function a '
            "docstring, or pass description=."
        )
    if isinstance(prompt_guidelines, str):
        raise TypeError(f'prompt_guidelines of tool "{name}" must be a list of strings')
    convert = None
    defaults: dict[str, object] = {}
    if parameters is None:
        parameters, defaults, convert, function = _typed(name, function)
    try:
        parameters = json_copy(parameters)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f'The parameters of tool "{name}" do not fit in JSON: {error}'
        ) from None
    if parameters.get("type") != "object":
        raise ValueError(f'The parameters of tool "{name}" must have the type "object"')
    try:
        jsonschema.validators.validator_for(
            parameters, default=jsonschema.Draft202012Validator
        ).check_schema(parameters)
    except jsonschema.SchemaError as error:
        raise ValueError(
            f'The parameters of tool "{name}" are not a valid JSON Schema: '
            f"{error.message}"
        ) from None
    if not convert:
        _check_takes_two(name, function)
    return RegisteredTool(
        {"name": name, "description": description, "parameters": parameters},
        function,
        " ".join(prompt_snippet.split()),
        tuple(rule.strip() for rule in prompt_guidelines),
        sequential,
        convert,
        defaults,
    )


def checked_extension(
    name: str, parameters: Mapping[str, object] | None, description: object
) -> dict[str, dict[str, Any]]:
    """What `extend_tool` was given, checked as `define_tool` checks a schema.

    Raises ValueError or TypeError, so that the extension that gave it fails to load.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
        raise ValueError(
            f'"{name}" cannot be the name of a tool. Use up to 64 letters, digits, '
            "underscores and dashes."
        )
    if not isinstance(parameters, Mapping) or not parameters:
        raise TypeError(
            f"extend_tool needs parameters=, a dictionary of the arguments to add to "
            f'the tool "{name}", each with its JSON Schema. It got {parameters!r}.'
        )
    if not isinstance(description, str):
        raise TypeError(
            f'The description that extends the tool "{name}" must be a string, not '
            f"{description!r}"
        )
    checked: dict[str, dict[str, Any]] = {}
    for key, schema in parameters.items():
        if not isinstance(key, str) or not key:
            raise TypeError(
                f'The arguments of the tool "{name}" are named by strings, not {key!r}'
            )
        if not isinstance(schema, Mapping):
            raise TypeError(
                f'The argument "{key}" of the tool "{name}" must have a JSON Schema as '
                f"a dictionary, not {schema!r}"
            )
        try:
            schema = json_copy(dict(schema))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f'The schema of the argument "{key}" of the tool "{name}" does not fit '
                f"in JSON: {error}"
            ) from None
        try:
            jsonschema.validators.validator_for(
                schema, default=jsonschema.Draft202012Validator
            ).check_schema(schema)
        except jsonschema.SchemaError as error:
            raise ValueError(
                f'The schema of the argument "{key}" of the tool "{name}" is not a '
                f"valid JSON Schema: {error.message}"
            ) from None
        checked[key] = schema
    return checked


def extended(
    tool: RegisteredTool,
    parameters: Mapping[str, Mapping[str, Any]],
    description: str,
    by: str,
) -> tuple[RegisteredTool, list[str]]:
    """The tool with the arguments and the description added, and those it has already.

    `by` is the extension that adds them, as `ExtensionError.extension` names it. An
    argument that exists is not replaced, as an extension may count on its schema.
    """
    declaration = json_copy(tool.declaration)
    properties = declaration["parameters"].setdefault("properties", {})
    existing = [key for key in parameters if key in properties]
    for key, schema in parameters.items():
        properties.setdefault(key, json_copy(schema))
    if description:
        own = tool.declaration["description"]
        declaration["description"] = (
            own + description if own.endswith((" ", "\n")) else f"{own} {description}"
        )
    return (
        replace(
            tool,
            declaration=declaration,
            added={
                **tool.added,
                **dict.fromkeys(frozenset(parameters) - set(existing), by),
            },
        ),
        existing,
    )


def _check_takes_two(name: str, function: ToolFunction) -> None:
    try:
        signature = inspect.signature(function)
    except ValueError:
        # Some functions written in C do not tell.
        return
    try:
        signature.bind({}, None)
    except TypeError as error:
        raise TypeError(
            f'With parameters=, ppi calls the function of tool "{name}" with the '
            f"arguments as one dictionary, and the context: {error}"
        ) from None


class _Schema(GenerateJsonSchema):
    """Leaves out the default values that JSON cannot hold, without a warning."""

    ignored_warning_kinds = {"skipped-choice", "non-serializable-default"}  # noqa: RUF012

    def encode_default(self, dft: object) -> object:
        try:
            return json_copy(super().encode_default(dft))
        except (TypeError, ValueError) as error:
            raise PydanticSerializationError(str(error)) from error


def _typed(
    name: str, function: ToolFunction
) -> tuple[
    dict[str, Any],
    dict[str, object],
    Callable[[dict[str, object]], object],
    ToolFunction,
]:
    """Its schema, its defaults, a check for its arguments, and a way to call it."""
    signature = inspect.signature(function)
    with _resolving_types(name):
        hints = typing.get_type_hints(function, include_extras=True)
    contexts = [key for key in signature.parameters if hints.get(key) is ToolContext]
    accepted = []
    for key, parameter in signature.parameters.items():
        if parameter.kind not in (
            parameter.POSITIONAL_OR_KEYWORD,
            parameter.KEYWORD_ONLY,
        ):
            raise TypeError(
                f'Tool "{name}" cannot have the parameter {parameter}. Name every '
                "argument, or describe them with parameters=."
            )
        if key in contexts:
            continue
        if key not in hints:
            raise TypeError(
                f'Parameter "{key}" of tool "{name}" needs a type, so that the model '
                "knows what to send. The type of the context is ToolContext."
            )
        if {ExtensionContext, ToolContext} & {hints[key], *typing.get_args(hints[key])}:
            raise TypeError(
                f'Parameter "{key}" of tool "{name}" must have the type ToolContext, '
                "and no other, to receive the context."
            )
        accepted.append(parameter.replace(annotation=hints[key]))

    def collect(**arguments: object) -> dict[str, object]:
        return arguments

    # Pydantic describes and validates the arguments of a function by its signature.
    # This one stands in for the tool, without the context and without running it.
    vars(collect)["__signature__"] = signature.replace(
        parameters=accepted, return_annotation=inspect.Signature.empty
    )
    collect.__annotations__ = {key.name: key.annotation for key in accepted}
    with _resolving_types(name):
        adapter: TypeAdapter[dict[str, object]] = TypeAdapter(collect)  # ty: ignore[invalid-type-form]
        schema = adapter.json_schema(schema_generator=_Schema)
    defaults = {
        key: json_copy(argument["default"])
        for key, argument in schema.get("properties", {}).items()
        if "default" in argument
    }

    def convert(arguments: dict[str, object]) -> dict[str, object]:
        return adapter.validate_json(json.dumps(arguments))

    def run(
        arguments: dict[str, object], ctx: ToolContext
    ) -> Awaitable[ToolOutput] | ToolOutput:
        # The function has its own defaults. JSON cannot hold every one of them.
        given = convert(_without(defaults, arguments))
        return function(**given, **dict.fromkeys(contexts, ctx))

    async def run_async(arguments: dict[str, object], ctx: ToolContext) -> ToolOutput:
        output = run(arguments, ctx)
        return await output if inspect.isawaitable(output) else output

    return schema, defaults, convert, run_async if _is_async(function) else run


@contextmanager
def _resolving_types(name: str) -> Generator[None]:
    try:
        yield
    # Pydantic's own error for this is a NameError, too.
    except (NameError, AttributeError, PydanticUserError) as error:
        cause = str(error)
        if isinstance(error, PydanticUserError):
            if error.code != "class-not-fully-defined":
                raise
            cause = "a model refers to a type that did not exist yet"
        raise TypeError(
            f'A type of tool "{name}" cannot be found: {cause}. Types must be defined '
            "at module level and imported at run time, not inside of extension() or "
            "under TYPE_CHECKING."
        ) from error


def to_result(output: object) -> ToolResult:
    if output is None:
        return {"content": []}
    if isinstance(output, str):
        return {"content": [{"type": "text", "text": output}]}
    try:
        return json_copy(_RESULT.validate_python(output))
    except ValidationError as error:
        raise TypeError(
            "The tool ran, but did not return a string or a valid ToolResult: "
            + "; ".join(problems(error)[:MAX_ERRORS])
        ) from None
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"The tool ran, but its result does not fit in JSON: {error}"
        ) from None


_RESULT = TypeAdapter(ToolResult)


async def call[**P, T](
    function: Callable[P, Awaitable[T] | T], *args: P.args, **kwargs: P.kwargs
) -> T:
    """Call code of an extension. See `contained`."""

    async def work() -> tuple[T] | Exception:
        try:
            with contained():
                result = function(*args, **kwargs)
                return (await result if inspect.isawaitable(result) else result,)
        except Exception as error:  # noqa: BLE001
            # Not raised here, because asyncio.run() reports what tasks raise at its end.
            return error

    caller = asyncio.current_task()
    before = caller.cancelling() if caller else 0
    try:
        # In its own task, so that it can cancel that one, and not the run.
        outcome = await asyncio.create_task(work())
    except asyncio.CancelledError as error:
        if caller and caller.cancelling() > before:
            raise
        raise RuntimeError("it was cancelled") from error
    if isinstance(outcome, Exception):
        raise outcome
    return outcome[0]


@contextmanager
def contained() -> Generator[None]:
    """Raise all that goes wrong in the code of an extension as an Exception.

    What does not come from the extension passes: Ctrl-C, and that the run is cancelled.
    """
    try:
        yield
    except (Exception, KeyboardInterrupt, GeneratorExit):
        raise
    except SystemExit as error:
        raise RuntimeError(f"it tried to exit with status {error.code}") from error
    except asyncio.CancelledError as error:
        task = asyncio.current_task()
        if task and task.cancelling():
            raise
        # Something it waited for was cancelled, and not the run.
        raise RuntimeError("it was cancelled") from error
    except BaseException as error:
        if isinstance(error, BaseExceptionGroup) and error.subgroup(KeyboardInterrupt):
            raise
        raise RuntimeError(f"it raised {describe(error, with_type=True)}") from error


def _without(
    defaults: dict[str, object], arguments: dict[str, object]
) -> dict[str, object]:
    """The arguments that are not only the default."""
    return {
        key: value
        for key, value in arguments.items()
        # As JSON, because in Python True equals 1.
        if key not in defaults or json.dumps(value) != json.dumps(defaults[key])
    }


def json_copy[T](value: T) -> T:
    return json.loads(json.dumps(value, allow_nan=False))


async def _in_thread[**P, T](
    function: Callable[P, T], *args: P.args, **kwargs: P.kwargs
) -> T:
    # Not asyncio.to_thread, because its threads keep a program that ends waiting for
    # a tool that never returns.
    future: concurrent.futures.Future[T] = concurrent.futures.Future()
    future.set_running_or_notify_cancel()
    context = contextvars.copy_context()

    def work() -> None:
        try:
            result = context.run(function, *args, **kwargs)
        except BaseException as error:  # noqa: BLE001, raised where it is awaited
            future.set_exception(error)
        else:
            future.set_result(result)

    threading.Thread(target=work, daemon=True).start()
    return await asyncio.wrap_future(future)


def _is_async(function: Callable[..., object]) -> bool:
    return inspect.iscoroutinefunction(function) or inspect.iscoroutinefunction(
        getattr(function, "__call__", None)  # noqa: B004, an object with async __call__
    )


def _validator(schema: dict[str, Any]) -> jsonschema.protocols.Validator:
    kind = jsonschema.validators.validator_for(
        schema, default=jsonschema.Draft202012Validator
    )
    # With an empty registry, a reference to another document is an error, not a download.
    return kind(schema, registry=Registry())


def _coerce(
    validator: jsonschema.protocols.Validator, arguments: dict[str, Any]
) -> None:
    """Accept what models often send.

    That is "5" for 5, null for an argument left out, and for a list its JSON as text or
    its only item.
    """
    for error in list(validator.iter_errors(arguments)):
        for cause in (error, *(error.context or ())):
            if cause.validator != "type" or not cause.absolute_path:
                continue
            *parents, key = cause.absolute_path
            holder: Any = arguments
            for parent in parents:
                holder = holder[parent]
            if cause.instance is None and isinstance(holder, dict):
                holder.pop(key, None)
                break
            value = cause.instance
            if isinstance(value, str):
                try:
                    value = json_copy(json.loads(value))
                except (ValueError, RecursionError):
                    continue
            expected = cause.validator_value
            expected = {expected} if isinstance(expected, str) else {*expected}
            if isinstance(value, dict) and cause is error:
                value = [value]
            if (
                isinstance(value, list)
                and "array" in expected
                or isinstance(value, bool)
                and "boolean" in expected
                or isinstance(value, int | float)
                and not isinstance(value, bool)
                and expected & {"number", "integer"}
            ):
                holder[key] = value
                break


def problems(error: ValidationError) -> list[str]:
    return [
        ".".join(map(str, problem["loc"])) + f": {problem['msg']}"
        if problem["loc"]
        else problem["msg"]
        for problem in error.errors(include_url=False)
    ]
