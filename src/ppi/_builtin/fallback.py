"""Go on with another model when the present one keeps failing.

A wrong key and a refused request are not switched: that is a mistake to fix, and not an
outage. ppi sends a failed request again three times before the agent settles, so this
only acts once it has.
"""

from ppi import (
    AgentEndEvent,
    AgentSettled,
    AssistantMessage,
    ExtensionAPI,
    ExtensionContext,
    Model,
    SettingsError,
)

SETTING = "fallbackModels"

GO_ON = (
    "The model {failed} keeps failing, so the work goes on with {next}. "
    "Go on with the same task."
)


def named(model: Model) -> str:
    return f"{model.provider}/{model.id}"


def extension(pi: ExtensionAPI) -> None:
    given = pi.get_settings().get(SETTING, [])
    if not isinstance(given, list) or not all(isinstance(n, str) for n in given):
        raise SettingsError(
            f'"{SETTING}" in the settings must be a list of models, such as '
            f'["provider/model"], not {given!r}.'
        )
    names: list[str] = []
    last: AssistantMessage | None = None

    @pi.on("session_start")
    def _(_: object, ctx: ExtensionContext) -> None:
        # Resolved once, so that an unknown name is an error at the start that names it.
        nonlocal names
        names = [named(ctx.models.find(name)) for name in given]

    @pi.on("agent_end")
    def _(event: AgentEndEvent, __: ExtensionContext) -> None:
        nonlocal last
        last = next(
            (m for m in reversed(event["messages"]) if m["role"] == "assistant"), None
        )

    @pi.on("agent_settled")
    def _(event: AgentSettled, ctx: ExtensionContext) -> None:
        if event["aborted"] or not last or last["stopReason"] != "error":
            return
        present = named(ctx.model)
        if present not in names:
            return
        after = names.index(present) + 1
        if after >= len(names):
            return
        following = names[after]
        pi.set_model(following)
        ctx.ui.notify(f"{present} keeps failing. Going on with {following}.", "warning")
        pi.send_user_message(GO_ON.format(failed=present, next=following))
