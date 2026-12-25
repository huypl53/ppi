"""Go on with another model when the present one keeps failing.

A wrong key and a refused request are not switched: that is a mistake to fix, and not an
outage. ppi sends a failed request again some times before the agent settles, so this
only acts once it has, and only when failures used all of them up.
"""

from ppi import (
    AgentEndEvent,
    AgentSettled,
    AssistantMessage,
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    Model,
    ModelNotFoundError,
    SessionStartEvent,
    SettingsError,
)

SETTING = "fallbackModels"
RETRY_SETTING = ("retry", "maxRetries")
"""Where in the settings the number of retries is: `retry.maxRetries`."""
DEFAULT_RETRIES = 3
"""Without that setting. ppi sends a failed request again this often, as in pi."""

GO_ON = (
    "The model {failed} keeps failing, so the work goes on with {next}. "
    "Go on with the same task."
)


def named(model: Model) -> str:
    return f"{model.provider}/{model.id}"


def max_retries(settings: dict[str, object]) -> int:
    """How often ppi sends a failed request again: `retry.maxRetries`, else the default.

    A value of another form is the default here. The core names what is wrong with it.
    """
    section = settings.get(RETRY_SETTING[0])
    value = section.get(RETRY_SETTING[1]) if isinstance(section, dict) else None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return DEFAULT_RETRIES


def is_failure(entry: object) -> bool:
    """An answer that failed."""
    match entry:
        case {
            "type": "message",
            "message": {"role": "assistant", "stopReason": "error"},
        }:
            return True
    return False


class KIND:
    """The kinds of audit entries, for patterns: a bare name in one only captures."""

    RETRIED = "request_retried"
    """ppi sends a request again."""


def retried(entry: object) -> int | None:
    """The `attempt` of an answer that ppi sent again because it failed, else None.

    An answer that did not fit is sent again after a compaction. That has the cause
    `overflow`, and is no outage: another model would get the same long conversation.
    """
    match entry:
        case {
            "customType": "ppi.audit",
            "data": {
                "kind": KIND.RETRIED,
                "request": "answer",
                "cause": "failed",
                "attempt": int(attempt),
            },
        }:
            return attempt
    return None


def used_all_retries(branch: list[dict[str, object]], retries: int) -> bool:
    """Whether the answer that failed last came after every retry was used, and in a run.

    Each retry leaves the audit entry `request_retried` in the session, right before the
    request that is sent again. Its `attempt` rises by one each time, so with all of them
    used the last has the number `retries`. From there the entries are counted back, and
    the numbers must fall by one, down to the first retry. Between two of them are the
    answer that failed and the `context_edit` that took it out of the context. Anything
    else ends the count: an answer that was fine, a tool result, or the message of the
    user.

    That tells an outage from a mistake to fix without reading the text of an error. A
    wrong key or a refused request is never sent again, so the last failed answer is
    never the end of such a run, unless all retries were used before it.

    shortcut: "three overloads, then a wrong key" cannot be told from an outage through
    the public API. Both leave the retries `retries` down to 1 before a last failed
    answer. What kind of failure an answer is, is only in its text, which is not parsed
    here. So that case switches too. Extensions get no `willRetry` of `agent_end`, and no
    `auto_retry_end`.
    """
    if not branch or not is_failure(branch[-1]):
        return False
    index, expected = len(branch) - 2, retries
    while index >= 0 and expected >= 1:
        if retried(branch[index]) != expected:
            return False
        index, expected = index - 1, expected - 1
        for _ in range(2):
            if index < 0 or is_failure(branch[index]):
                break
            if branch[index]["type"] != "context_edit":
                return False
            index -= 1
        if index >= 0 and is_failure(branch[index]):
            index -= 1
    return expected == 0


def extension(pi: ExtensionAPI) -> None:
    settings = pi.get_settings()
    given = settings.get(SETTING, [])
    if not isinstance(given, list) or not all(isinstance(n, str) for n in given):
        raise SettingsError(
            f'"{SETTING}" in the settings must be a list of models, such as '
            f'["provider/model"], not {given!r}.'
        )
    retries = max_retries(settings)
    names: list[str] = []
    """The models of the list as the session knows them, `provider/id`."""
    broken = ""
    """Why the list cannot be used, found at each start. No request goes out then."""
    last: AssistantMessage | None = None

    def read(ctx: ExtensionContext) -> None:
        """Find every model, so that a typo is found before the user counts on it.

        An extension can add a provider, so this needs the models of a context. A model
        can only be looked up in a handler, and `ppi` goes on after one that fails, so
        what is broken is kept and the run is stopped in `before_agent_start`.
        """
        nonlocal names, broken
        names, broken = [], ""
        for name in given:
            try:
                names.append(named(ctx.models.find(name)))
            except ModelNotFoundError as error:
                broken = (
                    f'"{SETTING}" in the settings names a model that is not known. '
                    f"Repair it and reload. {error}"
                )

    @pi.on("session_start")
    def _(_: SessionStartEvent, ctx: ExtensionContext) -> None:
        read(ctx)
        if broken:
            ctx.ui.notify(broken, "warning")

    @pi.on("before_agent_start")
    def _(event: BeforeAgentStartEvent, ctx: ExtensionContext) -> None:
        # No request goes out with a model that was not the one the user chose by mistake.
        if broken:
            ctx.abort()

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
        if not used_all_retries(ctx.session.get_branch(), retries):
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
