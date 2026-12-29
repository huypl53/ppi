"""Presets of a model, a thinking level, and whether the model reads images itself.

The settings hold them under `presets`, by name. Nothing is chosen by itself: a session
starts with its own model and level, and a preset applies only when the user asks for it.

A preset has `model`, `thinking` and, optionally, `imageModel`: `"main"`, when the model
reads images itself. Another model that reads them is a sub-agent, not a tool (#83).
"""

import asyncio
import base64
import stat
import struct
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import NotRequired, TypedDict, cast, get_args

from ppi import (
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    ImageContent,
    ModelNotFoundError,
    ModelRegistry,
    PpiError,
    SessionCompactEvent,
    SessionStartEvent,
    SettingsError,
    ThinkingLevel,
    ToolResultEvent,
    ToolResultPatch,
)

LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
FLAG = "preset"
SETTING = "presets"
MAIN = "main"
"""The `imageModel` that lets the main model read images itself."""
READ = "read"
KEYS = ("model", "thinking", "imageModel")

MAX_IMAGE_BYTES = 4_718_592 * 3 // 4
"""As in pi, 4.5 MB as base64, a little less than Anthropic takes. A larger one would stay
in the conversation, and the provider would refuse every later request."""
MAX_PNG_SIDE = 8000
"""How many pixels Anthropic takes. Pages in screenshots are often longer.

shortcut: only checked for PNG, read the size of JPEG, GIF and WebP too if that matters.
"""

# Told by their content, as pi does, and not by their name.
KINDS: tuple[tuple[str, Callable[[bytes], bool]], ...] = (
    ("image/jpeg", lambda head: head[:3] == b"\xff\xd8\xff" and head[3:4] != b"\xf7"),
    ("image/png", lambda head: head.startswith(b"\x89PNG\r\n\x1a\n") and _is_png(head)),
    ("image/gif", lambda head: head[:6] in (b"GIF87a", b"GIF89a")),
    ("image/webp", lambda head: head[:4] == b"RIFF" and head[8:12] == b"WEBP"),
)


def _is_png(head: bytes) -> bool:
    return len(head) >= 16 and head[12:16] == b"IHDR"


def image_kind(head: bytes) -> str | None:
    """The MIME type of the image that starts with `head`, or None if there is none."""
    return next((kind for kind, fits in KINDS if fits(head)), None)


class Preset(PpiError):
    """A preset that cannot be used. The message names it and how to fix it."""

    def __init__(self, name: str, cause: str) -> None:
        super().__init__(f'The preset "{name}" {cause.rstrip(".")}.')


class Choice(TypedDict):
    """A preset as the settings hold it."""

    model: str
    thinking: ThinkingLevel
    image_model: NotRequired[str]
    """Only `"main"`, the `imageModel` that lets the model read images itself."""


class Handed(TypedDict):
    """What a child session gets from its parent. Its model and level are its own."""

    mode: str | None
    broken: list[str]


def read(settings: dict[str, object]) -> dict[str, Choice]:
    """The presets of the settings, by name. Raises a SettingsError that names the preset.

    Nothing is checked against the models yet: a provider can be added by an extension,
    which has not loaded while this one reads the settings.
    """
    given = settings.get(SETTING, {})
    if not isinstance(given, dict):
        raise SettingsError(
            f'"{SETTING}" in the settings must be an object with a preset for each name, '
            f"not {given!r}"
        )
    found: dict[str, Choice] = {}
    for name, value in given.items():
        where = f"{SETTING}.{name}"
        if not isinstance(value, dict):
            raise SettingsError(f"{where} must be an object, not {value!r}")
        if unknown := [key for key in value if key not in KEYS]:
            raise SettingsError(
                f"{where} cannot have {', '.join(map(repr, unknown))}, only "
                f"{', '.join(map(repr, KEYS))}."
            )
        model = value.get("model")
        if not isinstance(model, str) or not model.strip():
            raise SettingsError(
                f'{where} needs a "model", as provider/model, not {model!r}'
            )
        level = value.get("thinking")
        if level not in LEVELS:
            raise SettingsError(
                f"{where} has the thinking level {level!r}. Choose from: "
                f"{', '.join(LEVELS)}"
            )
        image_model = value.get("imageModel")
        if image_model not in (None, MAIN):
            # 0.3.0 took provider/model, for its tool `look`.
            is_model = isinstance(image_model, str) and "/" in image_model
            raise SettingsError(
                f'{where} has the imageModel {image_model!r}. It is "{MAIN}" for a '
                "model that reads images itself, or left out."
                + (
                    " To have another model read images, remove the key from the preset, "
                    f'and describe an agent with "model: {image_model}" and '
                    '"imageModel: main" in ~/.ppi/agents/ or in .ppi/agents/ of the '
                    'project. See "An agent that reads images" in '
                    "docs/reference/built-in-extensions.md."
                    if is_model
                    else ""
                )
            )
        found[name] = {
            "model": model,
            "thinking": level,
            **({} if image_model is None else {"image_model": image_model}),
        }
    return found


def describe(name: str, presets: dict[str, Choice], in_use: bool) -> str:
    """One line of the list: the preset, its model and level, marked if it is in use."""
    preset = presets[name]
    images = preset.get("image_model")
    return (
        f"{'* ' if in_use else '  '}{name}: {preset['model']}, thinking "
        f"{preset['thinking']}" + (f", images {images}" if images else "")
    )


def extension(pi: ExtensionAPI) -> None:
    pi.register_flag(FLAG, type=str, description="start with this preset")
    presets = read(pi.get_settings())
    got: dict[str, ThinkingLevel] = {}
    """The level that the model really got from a preset, if it lacks the wanted one."""
    mode: str | None = None
    """The `imageModel` of the preset in use: None or `MAIN`."""

    def checked(name: str, models: ModelRegistry) -> Choice:
        """The preset, once all providers are known. Raises a Preset that names it.

        An extension can add a provider, so this needs the models of a context. Which
        models read images is declared and not found out, as in pi.
        """
        preset = presets[name]
        try:
            found = models.find(preset["model"])
        except ModelNotFoundError as error:
            raise Preset(name, f"cannot be used: {error}") from None
        if preset.get("image_model") == MAIN and "image" not in found.input:
            raise Preset(
                name,
                f"cannot be used: its model {found.provider}/{found.id} does not read "
                'images. Add "input": ["text", "image"] to its entry in '
                f"providers.{found.provider}.models, or choose a model that does",
            )
        return preset

    def apply(name: str, ctx: ExtensionContext) -> None:
        """Switch to a preset. The session records it, with this extension.

        Raises a Preset if its model cannot be used, also for a missing API key. The
        session keeps its model then.
        """
        if name not in presets:
            raise Preset(
                name,
                "is not in the settings. Choose from: "
                f"{', '.join(presets) or '(none)'}",
            )
        preset = checked(name, ctx.models)
        model, level = preset["model"], preset["thinking"]
        try:
            pi.set_model(model)
        except PpiError as error:
            raise Preset(name, f"cannot be used: {error}") from None
        pi.set_thinking_level(level)
        got[name] = pi.get_thinking_level()
        if preset.get("image_model") or mode or is_flag_waiting(ctx):
            # So that a continued session has the same tools again. A preset without an
            # image model is written only when it ends another mode.
            pi.append_entry(pi.name, {"preset": name})
        use(preset.get("image_model"), ctx, preset["model"])

    def use(image_model: str | None, ctx: ExtensionContext, model: str = "") -> None:
        """From the next request on, `read` gives the image to the model, or not.

        In `MAIN`, the model is told that `read` gives it images, since the description
        of that tool stays as it is. `model` is the main model as provider/id, or the
        one in use. The note says which model, so it is not sent again while it is in
        the conversation since the last compaction.
        """
        nonlocal mode
        mode = image_model
        if gives_images(ctx):
            # The context still has the model from before a switch in this handler.
            tell(model or ctx.model.provider + "/" + ctx.model.id, ctx)

    def tell(model: str, ctx: ExtensionContext) -> None:
        """Say in the conversation that `read` gives the model images, unless it is there."""
        text = (
            f"Images go to you, {model}: read gives you an image file (PNG, JPEG, GIF, "
            "WebP) as it is, with a line that names the file and its type."
        )
        # Since the last compaction, which may have summed the note away.
        branch = ctx.session.get_branch()
        last = max(
            (i for i, entry in enumerate(branch) if entry.get("type") == "compaction"),
            default=-1,
        )
        if any(
            entry.get("type") == "custom_message"
            and entry.get("customType") == pi.name
            and _holds(entry.get("content"), text)
            for entry in branch[last + 1 :]
        ):
            return
        pi.send_message(
            {"customType": pi.name, "content": text, "display": True},
            trigger_turn=False,
        )

    def last_record(ctx: ExtensionContext) -> dict[str, object]:
        """What this extension wrote last into the session."""
        for entry in reversed(ctx.session.get_branch()):
            if entry.get("type") == "custom" and entry.get("customType") == pi.name:
                data = entry.get("data")
                return data if isinstance(data, dict) else {}
        return {}

    def is_flag_waiting(ctx: ExtensionContext) -> bool:
        """Whether `--preset` could not be used, and has to be once that is repaired."""
        return "waiting" in last_record(ctx)

    broken: list[str] = []
    """Why presets cannot be used, found at each start. No request goes out then."""

    handed = cast(Handed | None, pi.hand_on(lambda: Handed(mode=mode, broken=broken)))

    @pi.on("session_start")
    def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        # Every one, so that a typo is found before the user counts on a preset.
        broken[:] = handed["broken"] if handed else []
        if handed:
            # Not found out again, and no `--preset`: the parent has decided both.
            # The creator may have chosen the image model for this sub-agent alone,
            # with `options` of `create_child_session`, as `builtin:subagent` does for
            # `imageModel` in a file of an agent. It wins over the mode of the parent.
            for cause in broken:
                ctx.ui.notify(cause, "warning")
            use(chosen_image_model() or handed["mode"], ctx)
            return
        for name in presets:
            try:
                checked(name, ctx.models)
            except Preset as error:
                broken.append(str(error))
        for cause in broken:
            ctx.ui.notify(cause, "warning")
        # Another session keeps the model in use, or has one of its own. A reload keeps
        # what was chosen since the start, unless the flag could not be used then.
        is_start = event["reason"] == "startup" or (
            event["reason"] == "reload" and is_flag_waiting(ctx)
        )
        chosen = pi.get_flag(FLAG) if is_start else None
        if chosen is not None and not broken:
            try:
                apply(str(chosen), ctx)
            except Preset as error:
                broken.append(str(error))
                ctx.ui.notify(str(error), "warning")
        if chosen is not None:
            if broken and not is_flag_waiting(ctx):
                pi.append_entry(pi.name, {"waiting": str(chosen)})
            return
        # A continued session has the preset of its last choice again, and with it the
        # same tools. A new conversation, as after /new, has chosen none.
        use(None, ctx)
        name = last_record(ctx).get("preset")
        if isinstance(name, str) and name in presets:
            with suppress(Preset):
                use(checked(name, ctx.models).get("image_model"), ctx)

    @pi.on("session_compact")
    def compacted(event: SessionCompactEvent, ctx: ExtensionContext) -> None:
        """The summary may have summed the note away, and the model may have changed."""
        if gives_images(ctx):
            tell(ctx.model.provider + "/" + ctx.model.id, ctx)

    @pi.on("before_agent_start")
    def refuse(event: BeforeAgentStartEvent, ctx: ExtensionContext) -> None:
        """A preset that cannot be used: no request goes out with another model by mistake.

        `ppi` goes on after a handler that fails, so the run is stopped here, where it
        has begun and can be. The reason was reported at the start.
        """
        if broken:
            ctx.abort()
        elif handed and gives_images(ctx):
            # `fallback` may have switched to a model that reads them, unlike the first.
            tell(ctx.model.provider + "/" + ctx.model.id, ctx)

    def complete(typed: str) -> dict[str, str]:
        parts = typed.casefold().split()
        return {
            name: describe(name, presets, False).partition(": ")[2]
            for name in presets
            if all(part in name.casefold() for part in parts)
        }

    @pi.register_command(FLAG, completions=complete)
    def preset(arguments: str, ctx: ExtensionContext) -> None:
        """Switch the model and thinking level together, as a preset in the settings"""
        name = arguments.strip()
        if name:
            apply(name, ctx)
            chosen = presets[name]
            note = f"Now using {name}: {chosen['model']}, thinking {got[name]}."
            if got[name] != chosen["thinking"]:
                note += f" The model does not have the level {chosen['thinking']}."
            ctx.ui.notify(note)
            return
        if not presets:
            ctx.ui.notify(
                f'There is no preset. Add one under "{SETTING}" in the settings.'
            )
            return
        lines = [
            "Presets. * marks the one in use. Choose one with /preset NAME:",
            *(describe(one, presets, is_in_use(one, ctx)) for one in presets),
        ]
        ctx.ui.notify("\n".join(lines))

    def is_in_use(name: str, ctx: ExtensionContext) -> bool:
        """Whether the session has the model, the level and the mode of this preset."""
        chosen = presets[name]
        return (
            f"{ctx.model.provider}/{ctx.model.id}" == chosen["model"]
            and pi.get_thinking_level() == got.get(name, chosen["thinking"])
            and chosen.get("image_model") == mode
        )

    def chosen_image_model() -> str | None:
        """The `imageModel` that the creator of this child session chose, if a fitting one.

        `builtin:subagent` has checked the value against the models. Anything else is a
        mistake of the creator, which is reported there, so here it counts as none.
        """
        value = pi.child_options.get("imageModel")
        return MAIN if value == MAIN else None

    def is_builtin(name: str) -> bool:
        """Whether the tool of this name is that of ppi itself, and `--tools` has it."""
        return any(
            tool.name == name and tool.extension is None for tool in pi.get_all_tools()
        )

    def gives_images(ctx: ExtensionContext) -> bool:
        """Whether `read` gives images to the model.

        That of a child session need not be the one of the preset, which reads them.
        """
        return (
            mode == MAIN
            and is_builtin(READ)
            and (handed is None or "image" in ctx.model.input)
        )

    # ---- `read` gives the image to the main model, with a preset whose imageModel is
    # "main" ----

    @pi.on("tool_result")
    async def read_image(
        event: ToolResultEvent, ctx: ExtensionContext
    ) -> ToolResultPatch | None:
        """Replace what `read` made of an image by the image, as pi does."""
        if event["toolName"] != READ or event["isError"] or not gives_images(ctx):
            return None
        path = event["input"].get("path")
        if not isinstance(path, str):
            return None
        try:
            picture = await image_at(ctx, path)
        except ValueError as error:
            return {"content": [{"type": "text", "text": str(error)}], "isError": True}
        if picture is None:
            # A text file, whatever its name says: `read` has read it as text.
            return None
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"Read image file {path} [{picture['mimeType']}]",
                },
                picture,
            ]
        }


def _holds(content: object, text: str) -> bool:
    """Whether the content of a custom message has this text."""
    if isinstance(content, str):
        return content == text
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("text") == text for block in content
    )


async def image_at(ctx: ExtensionContext, shown: str) -> ImageContent | None:
    """The image at `shown`, told by its content, or None if the file is no image.

    Raises a ValueError that names the file and says why it cannot be an image. No
    offset and limit, as in pi: an image is read whole.
    """
    # In a thread: the home directory may be on a slow disk.
    return await asyncio.to_thread(_read_image, ctx.cwd, shown)


def _read_image(cwd: str, shown: str) -> ImageContent | None:
    path = Path(shown)
    path = (
        path.expanduser()
        if shown == "~" or shown.startswith("~/")
        else Path(cwd, shown)
    )
    try:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"{shown} is not a regular file. Use an image file.")
        with path.open("rb") as stream:
            head = stream.read(4100)
            kind = image_kind(head)
            if kind is None:
                return None
            if info.st_size > MAX_IMAGE_BYTES:
                raise ValueError(
                    f"{shown} is {_size(info.st_size)}, which is too large for a "
                    "request. An image may be at most "
                    f"{_size(MAX_IMAGE_BYTES)}, and ppi does not resize it. Make it "
                    "smaller, and then try again."
                )
            if kind == "image/png":
                side = max(struct.unpack(">II", head[16:24].ljust(8, b"\0")))
                if side > MAX_PNG_SIDE:
                    raise ValueError(
                        f"{shown} is {side:,} pixels long, and a request takes at most "
                        f"{MAX_PNG_SIDE:,}. ppi does not resize it. Cut it into parts, or "
                        "make it smaller, and then try again."
                    )
            data = head + stream.read()
    except OSError as error:
        raise ValueError(f"{shown}: {error.strerror or error}") from None
    return {"type": "image", "data": base64.b64encode(data).decode(), "mimeType": kind}


def _size(count: int) -> str:
    if count < 1024 * 1024:
        return f"{count / 1024:.1f}KB"
    return f"{count / 1024 / 1024:.1f}MB"
