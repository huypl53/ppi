"""Go on with another model when the present one keeps failing.

A wrong key and a refused request are not switched: that is a mistake to fix, and not an
outage. ppi sends a failed request again before the agent settles, so this acts only
once it has, and only when failures used every retry up.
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
"""Without that setting. So often ppi sends a failed request again, as in pi."""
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


def retries_at_the_end(branch: list[dict[str, object]]) -> list[int]:
    """The numbers of the retries that come before the answer that failed last.

    Each retry leaves the audit entry `request_retried` in the session, right before the
    request that is sent again. Its `attempt` rises by one each time. These entries are
    taken from the end, and so are the numbers in the order newest first. Between two of
    them are the answer that failed and the `context_edit` that took it out of the
    context. Anything else ends the count: an answer that was fine, a tool result, or the
    message of the user. Nothing is read from the text of an error.
    """
    if not branch or not is_failure(branch[-1]):
        return []
    found: list[int] = []
    index = len(branch) - 2
    while index >= 0 and (attempt := retried(branch[index])) is not None:
        found.append(attempt)
        index -= 1
        for _ in range(2):
            if index < 0 or is_failure(branch[index]):
                break
            if branch[index]["type"] != "context_edit":
                return found
            index -= 1
        if index >= 0 and is_failure(branch[index]):
            index -= 1
    return found


def used_all_retries(branch: list[dict[str, object]], retries: int) -> bool:
    """Whether a brief failure used every retry before the answer that failed last.

    In the session, an outage is a run of retries whose numbers fall by one from the
    last retry down to the first. So the numbers, newest first, must be
    `[retries, retries - 1, …, 1]`. With no retries at all, one failed answer is enough.

    A wrong key or a refused request is never sent again. So when one ends the prompt,
    the run of retries before it is too short: the last failed answer is not followed by
    a retry. That tells it from an outage without reading the text of an error.

    `retries` is how often ppi retries, so it has to be what the core does. If the
    settings said more than it does, a run could never be long enough and nothing would
    ever switch.

    shortcut: "three overloads, then a wrong key" cannot be told from an outage through
    the public API. Both leave the numbers 3, 2, 1 before a last failed answer. What kind
    of failure an answer is, is only in its text, which is not parsed here. So that case
    switches too. Extensions get no `willRetry` of `agent_end` and no `auto_retry_end`,
    which would tell it.
    """
    numbers = retries_at_the_end(branch)
    if not numbers:
        return retries == 0 and bool(branch) and is_failure(branch[-1])
    return numbers == list(range(retries, 0, -1))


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
    """The models of the list as the session knows them, `provider/id`. Empty if one is
    not known: then nothing of the list is used."""
    broken: list[str] = []
    """The names that no provider has, found at each start. No request goes out then."""
    last: AssistantMessage | None = None

    def read(ctx: ExtensionContext) -> None:
        """Find every model, so that a typo is found before the user counts on the list.

        An extension can add a provider, so this needs the models of a context. A model
        can only be looked up in a handler, and `ppi` goes on after one that fails, so
        the names that are not known are kept, and the run is stopped in
        `before_agent_start`.
        """
        nonlocal names, broken
        names, broken = [], []
        for name in given:
            try:
                names.append(named(ctx.models.find(name)))
            except ModelNotFoundError as error:
                # Nothing of a list with a typo is guessed at, so all of it is unused.
                names, broken = [], [f"{name}: {error}"]
                break

    @pi.on("session_start")
    def _(_: SessionStartEvent, ctx: ExtensionContext) -> None:
        read(ctx)
        for name in broken:
            ctx.ui.notify(
                f'"{SETTING}" in the settings names a model that is not known. Repair it '
                f"and reload. {name}",
                "warning",
            )

    @pi.on("before_agent_start")
    def _(_: BeforeAgentStartEvent, ctx: ExtensionContext) -> None:
        # No request goes out with a list that cannot be used as the user wrote it.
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
        present = named(ctx.model)
        if broken or present not in names:
            return
        if not used_all_retries(ctx.session.get_branch(), retries):
            return
        after = names.index(present) + 1
        if after >= len(names):
            return
        following = names[after]
        pi.set_model(following)
        ctx.ui.notify(f"{present} keeps failing. Going on with {following}.", "warning")
        pi.send_user_message(GO_ON.format(failed=present, next=following))
