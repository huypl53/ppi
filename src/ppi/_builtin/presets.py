"""Presets of a model and a thinking level, chosen together with `/preset` or `--preset`.

The settings hold them under `presets`, by name. Nothing is chosen by itself: a session
starts with its own model and level, and a preset applies only when the user asks for it.
"""

from typing import get_args

from ppi import (
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    ModelNotFoundError,
    ModelRegistry,
    PpiError,
    SessionStartEvent,
    SettingsError,
    ThinkingLevel,
)

LEVELS: tuple[ThinkingLevel, ...] = get_args(ThinkingLevel)
FLAG = "preset"
SETTING = "presets"
# What a preset can set. Tools and instructions may follow in another issue.
KEYS = ("model", "thinking")


class Preset(PpiError):
    """A preset that cannot be used. The message names it and how to fix it."""

    def __init__(self, name: str, cause: str) -> None:
        super().__init__(f'The preset "{name}" {cause.rstrip(".")}.')


def read(settings: dict[str, object]) -> dict[str, tuple[str, ThinkingLevel]]:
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
    found: dict[str, tuple[str, ThinkingLevel]] = {}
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
        found[name] = (model, level)
    return found


def describe(
    name: str, presets: dict[str, tuple[str, ThinkingLevel]], in_use: bool
) -> str:
    """One line of the list: the preset, its model and level, marked if it is in use."""
    model, level = presets[name]
    return f"{'* ' if in_use else '  '}{name}: {model}, thinking {level}"


def extension(pi: ExtensionAPI) -> None:
    pi.register_flag(FLAG, type=str, description="start with this preset")
    presets = read(pi.get_settings())
    got: dict[str, ThinkingLevel] = {}
    """The level that the model really got from a preset, if it lacks the wanted one."""

    def checked(name: str, models: ModelRegistry) -> tuple[str, ThinkingLevel]:
        """The preset, once all providers are known. Raises a Preset that names it.

        An extension can add a provider, so this needs the models of a context.
        """
        model, level = presets[name]
        try:
            models.find(model)
        except ModelNotFoundError as error:
            raise Preset(name, f"cannot be used: {error}") from None
        return model, level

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
        model, level = checked(name, ctx.models)
        try:
            pi.set_model(model)
        except PpiError as error:
            raise Preset(name, f"cannot be used: {error}") from None
        pi.set_thinking_level(level)
        got[name] = pi.get_thinking_level()

    broken: list[Preset] = []
    """Why presets cannot be used, found at each start. No request goes out then."""

    @pi.on("session_start")
    def start(event: SessionStartEvent, ctx: ExtensionContext) -> None:
        # Every one, so that a typo is found before the user counts on a preset.
        broken[:] = []
        for name in presets:
            try:
                checked(name, ctx.models)
            except Preset as error:
                broken.append(error)
        for error in broken:
            ctx.ui.notify(str(error), "warning")
        # Another session keeps the model in use, or has one of its own.
        is_start = event["reason"] in ("startup", "reload")
        chosen = pi.get_flag(FLAG) if is_start else None
        if chosen is not None and not broken:
            try:
                apply(str(chosen), ctx)
            except Preset as error:
                broken.append(error)
                ctx.ui.notify(str(error), "warning")

    @pi.on("before_agent_start")
    def refuse(event: BeforeAgentStartEvent, ctx: ExtensionContext) -> None:
        """A preset that cannot be used: no request goes out with another model by mistake.

        `ppi` goes on after a handler that fails, so the run is stopped here, where it
        has begun and can be. The reason was reported at the start.
        """
        if broken:
            ctx.abort()

    def complete(typed: str) -> dict[str, str]:
        parts = typed.casefold().split()
        return {
            name: f"{model}, thinking {level}"
            for name, (model, level) in presets.items()
            if all(part in name.casefold() for part in parts)
        }

    @pi.register_command(FLAG, completions=complete)
    def preset(arguments: str, ctx: ExtensionContext) -> None:
        """Switch the model and thinking level together, as a preset in the settings"""
        name = arguments.strip()
        if name:
            apply(name, ctx)
            model, level = presets[name]
            note = f"Now using {name}: {model}, thinking {got[name]}."
            if got[name] != level:
                note += f" The model does not have the level {level}."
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
        """Whether the session has the model and the level of this preset now."""
        model, level = presets[name]
        return f"{ctx.model.provider}/{ctx.model.id}" == model and (
            pi.get_thinking_level() == got.get(name, level)
        )
