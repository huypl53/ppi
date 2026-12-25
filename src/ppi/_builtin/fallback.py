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
    SessionStartEvent,
    SettingsError,
)

SETTING = "fallbackModels"

GO_ON = (
    "The model {failed} keeps failing, so the work goes on with {next}. "
    "Go on with the same task."
)
RETRIED = "request_retried"
"""The kind of the audit entry that ppi writes before a request is sent again."""


def named(model: Model) -> str:
    return f"{model.provider}/{model.id}"


def was_retried(branch: list[dict[str, object]]) -> bool:
    """Whether ppi sent the last request again, so the failure may be over soon.

    A wrong key or a refused request is never sent again, and the session then has no
    `request_retried` after the last message of the user. Counting failed answers is not
    enough: three brief ones in an earlier prompt would make a single new one count.
    """
    for entry in reversed(branch):
        match entry:
            case {"type": "message", "message": {"role": "user"}}:
                return False
            case {"customType": "ppi.audit", "data": {"kind": kind, "cause": cause}}:
                # Not as a pattern: a bare name there would capture, and match any kind.
                # An answer that did not fit is sent again after a compaction, which is
                # no outage: another model would get the same long conversation.
                return kind == RETRIED and cause == "failed"
    return False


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
    def _(_: SessionStartEvent, ctx: ExtensionContext) -> None:
        # Resolved once, with the models as the session knows them, so that "id" and
        # "provider/id" are the same below. An unknown name raises here, which is
        # reported and leaves the list empty: a model can only be looked up in a handler.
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
        if not was_retried(ctx.session.get_branch()):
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
