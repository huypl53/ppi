"""Go on with another model when the present one keeps failing.

A wrong key and a refused request are not switched: that is a mistake to fix, and not an
outage. ppi tells the two apart, and sends a failed request again before the agent settles.
A model of the list whose key is missing cannot be asked: it is left out with a warning,
and the one after it is tried.
"""

from ppi import (
    AgentSettled,
    APIKeyError,
    BeforeAgentStartEvent,
    ExtensionAPI,
    ExtensionContext,
    Model,
    ModelNotFoundError,
    SessionStartEvent,
    SettingsError,
)

SETTING = "fallbackModels"
GO_ON = (
    "The model {failed} keeps failing, so the work goes on with {next}. "
    "Go on with the same task."
)
LEFT_OUT = f'"{SETTING}" names {{model}}, but it is left out: {{reason}}'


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
    """The models of the list as the session knows them, `provider/id`. Empty if one is
    not known: then nothing of the list is used."""
    broken: list[str] = []
    """The names that no provider has, found at each start. No request goes out then."""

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
        # Going back to one that has failed would never end.
        names = list(dict.fromkeys(names))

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

    @pi.on("agent_settled")
    def _(event: AgentSettled, ctx: ExtensionContext) -> None:
        present = named(ctx.model)
        if "isOutage" not in event or present not in names:
            return
        # A model whose key is missing cannot be asked, so it is left out with a warning,
        # and the one after it is tried. An outage is just when the list is needed.
        for following in names[names.index(present) + 1 :]:
            try:
                pi.set_model(following)
            except APIKeyError as error:
                ctx.ui.notify(LEFT_OUT.format(model=following, reason=error), "warning")
                continue
            break
        else:
            # None of the rest can be used: the run ends with the error of the model
            # that failed, as after the last of the list.
            return
        ctx.ui.notify(f"{present} keeps failing. Going on with {following}.", "warning")
        pi.send_user_message(GO_ON.format(failed=present, next=following))
