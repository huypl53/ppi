"""Known models, with their limits and prices, and how a model is chosen."""

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, get_args
from uuid import uuid4

from ppi._http import check_address
from ppi._images import image_tokens
from ppi._local import enabled_extensions
from ppi._names import NEAR, misspelled
from ppi._types import (
    AgentMessage,
    AssistantMessage,
    CompactionSettings,
    Content,
    Cost,
    ImageContent,
    Message,
    ModelNotFoundError,
    PpiError,
    SettingsError,
    TextContent,
    ThinkingLevel,
    Usage,
)

if TYPE_CHECKING:
    from ppi._custom import StreamFunction


RESERVE_TOKENS = 16_384
KEEP_RECENT_TOKENS = 20_000
IDLE_TIMEOUT_MS = 300_000


class Rates(TypedDict):
    """Prices in USD per million tokens."""

    input: float
    output: float
    cacheRead: float
    cacheWrite: float


class PriceTier(Rates):
    """Prices of a whole request whose input is longer than `inputTokensAbove`."""

    inputTokensAbove: int


class ModelCost(Rates):
    tiers: NotRequired[list[PriceTier]]


@dataclass(frozen=True)
class Model:
    """A model of one provider. What is not known about it is None."""

    provider: str
    id: str
    base_url: str
    key_variable: str | None = None
    """The environment variable that holds the API key, if one is needed."""
    context_window: int | None = None
    max_tokens: int | None = None
    cost: ModelCost | None = None
    api: str = "openai-completions"
    """Or "openai-responses" or "anthropic-messages", or what the extension calls it that
    streams the replies."""
    reasoning: bool = True
    """Whether the model can be asked to think. A model that cannot only gets "off"."""
    input: tuple[Literal["text", "image"], ...] = ("text",)
    """What the model can read. One without "image" gets a note in place of each image."""
    _stream_simple: "StreamFunction | None" = field(default=None, repr=False)
    """Of the extension that does so."""
    _has_registered_address: bool = field(default=False, repr=False)
    """Whether the address comes from an extension."""

    @property
    def is_known(self) -> bool:
        """Whether it is in the built-in table, so that its way of thinking is known."""
        return is_known(f"{self.provider}/{self.id}")

    @property
    def _address_setting(self) -> str:
        """What to check if the address does not work."""
        if self._has_registered_address:
            return f"{self.provider}'s baseUrl"
        built_in = _PROVIDERS.get(self.provider)
        if built_in and built_in.base_url == self.base_url:
            return f"the address {self.base_url}"
        return f"providers.{self.provider}.baseUrl"


def _rates(
    input_: float, output: float, cache_read: float, cache_write: float
) -> Rates:
    return {
        "input": input_,
        "output": output,
        "cacheRead": cache_read,
        "cacheWrite": cache_write,
    }


def _tiered(above: int, base: Rates, long: Rates) -> ModelCost:
    return {**base, "tiers": [{**long, "inputTokensAbove": above}]}


type _Limits = tuple[int, int, Rates | ModelCost]


class _Retry(TypedDict, total=False):
    """What the settings say about retries, before pi's defaults are added."""

    enabled: bool
    maxRetries: int
    baseDelayMs: int
    maxAgentDelayMs: int


def idle_seconds(value: object) -> float | None:
    """`httpIdleTimeoutMs` as seconds, or None if it is off. As in pi's
    `parseHttpIdleTimeoutMs`: a number, zero or more, that rounds down; `"disabled"`,
    case-insensitive and trimmed, is off; a number as text is read; anything else, also
    an empty text, is a `SettingsError` that names the setting. It is not a limit on
    the whole answer, only on the time without any byte.
    """
    name = 'httpIdleTimeoutMs must be a number of milliseconds, zero or more, or "disabled"'
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "disabled":
            return None
        try:
            value = float(text)
        except ValueError:
            raise SettingsError(f"{name}, not {text!r}.") from None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise SettingsError(f"{name}.")
    if not math.isfinite(value) or value < 0:
        raise SettingsError(f"{name}, not {value!r}.")
    return math.floor(value) / 1000 or None


def _gpt(
    input_: float, output: float, cache_read: float, cache_write: float
) -> _Limits:
    base = _rates(input_, output, cache_read, cache_write)
    long = _rates(input_ * 2, output * 1.5, cache_read * 2, cache_write * 2)
    return 272_000, 128_000, _tiered(272_000, base, long)


# Context window, output limit and prices, copied from the catalog in pi 1.11.0, where
# all of these models read images. Its context window for GPT is the input that OpenAI
# bills at the normal price. The models themselves accept more.
_TABLE: dict[str, dict[str, _Limits]] = {
    "anthropic": {
        "claude-fable-5-2": (1_000_000, 128_000, _rates(8, 40, 0.2, 10)),
        "claude-fable-5-1": (1_000_000, 128_000, _rates(10, 50, 0.25, 12.5)),
        "claude-opus-5-6": (1_000_000, 128_000, _rates(4, 20, 0.2, 5)),
        "claude-opus-5-5": (1_000_000, 128_000, _rates(4, 20, 0.2, 5)),
        "claude-sonnet-5-6": (1_000_000, 128_000, _rates(2, 10, 0.1, 2.5)),
        "claude-sonnet-5-5": (1_000_000, 128_000, _rates(2, 10, 0.1, 2.5)),
        "claude-haiku-5-5": (
            1_000_000,
            128_000,
            _tiered(
                100_000, _rates(0.1, 0.5, 0.01, 0.125), _rates(0.5, 2.5, 0.05, 0.625)
            ),
        ),
    },
    "openai": {
        "gpt-6.3-astra": _gpt(8, 40, 0.4, 10),
        "gpt-6.2-sol": _gpt(2, 10, 0.1, 2.5),
        "gpt-6.1-terra": _gpt(1, 5, 0.05, 1.25),
        "gpt-6-luna": _gpt(0.1, 0.5, 0.01, 0.125),
    },
}

# Copied from there as well. The others always think. All take the levels from "low" on.
_CAN_ANSWER_WITHOUT_THINKING = ("claude-haiku-5-5", "gpt-6.1-terra", "gpt-6-luna")

# Each is also what a model of that provider is when nothing else is known about it.
_PROVIDERS = {
    "anthropic": Model(
        *("anthropic", "", "https://api.anthropic.com", "ANTHROPIC_API_KEY"),
        api="anthropic-messages",
    ),
    "openai": Model(
        *("openai", "", "https://api.openai.com/v1", "OPENAI_API_KEY"),
        api="openai-responses",
    ),
}


class Models:
    """The built-in providers and models, with the settings applied to them."""

    def __init__(self, settings: Mapping[str, object]) -> None:
        self._settings = _object(settings, "The settings")
        self._providers = dict(_PROVIDERS)
        self._known: dict[tuple[str, str], Model] = {}
        configured = _object(self._settings.get("providers", {}), "providers")
        for name, value in configured.items():
            self._providers[name] = _provider(
                name, value, self._providers.get(name) or Model(name, "", "")
            )
        for name, provider in self._providers.items():
            for id_, (window, limit, prices) in _TABLE.get(name, {}).items():
                self._known[name, id_] = replace(
                    provider,
                    id=id_,
                    context_window=window,
                    max_tokens=limit,
                    cost=prices,
                    input=("text", "image"),
                )
        for name, value in configured.items():
            self._add_models(name, _object(value, f"providers.{name}"))
        self._unregistered = dict(self._providers), dict(self._known)
        # All of it now, so that no switch to another model can fail because of it.
        compaction = _object(self._settings.get("compaction", {}), "compaction")
        enabled = compaction.get("enabled", True)
        if not isinstance(enabled, bool):
            raise SettingsError("compaction.enabled must be true or false.")
        where = "compaction.modelOverrides"
        overrides = _object(compaction.get("modelOverrides", {}), where)
        self._compacts = enabled
        self._compaction = _compaction(compaction, "compaction")
        self._compaction_overrides = {
            name: _compaction(value, f'{where}["{name}"]')
            for name, value in overrides.items()
        }
        self.retry = _retry(self._settings.get("retry", {}))
        self.idle_seconds = idle_seconds(
            self._settings.get("httpIdleTimeoutMs", IDLE_TIMEOUT_MS)
        )
        audits_changes = self._settings.get("auditChanges", False)
        if not isinstance(audits_changes, bool):
            raise SettingsError("auditChanges must be true or false.")
        self.audits_changes = audits_changes
        """Whether the audit also holds what an extension changed."""

    def registration(
        self,
        name: str,
        config: Mapping[str, object],
        stream_simple: "StreamFunction | None",
    ) -> Callable[[], None]:
        """Check the provider of an extension, and return the function that adds it.

        It changes what is built in or set, and not what another extension registered:
        the key of one could go to the address of the other.
        """
        if not (isinstance(name, str) and name):
            raise SettingsError("A provider needs a name.")
        settings = _object(config, f"providers.{name}")
        accepted = ("baseUrl", "apiKey", "api", "models")
        if unknown := [key for key in settings if key not in accepted]:
            raise SettingsError(
                f"providers.{name} cannot have {', '.join(unknown)}, only "
                f"{', '.join(accepted)}."
            )
        if stream_simple is not None and not callable(stream_simple):
            raise TypeError(f"stream_simple must be a function, not {stream_simple!r}")
        providers, known = self._unregistered
        provider = _provider(
            name,
            settings,
            providers.get(name) or Model(name, "", ""),
            by_extension=True,
            stream_simple=stream_simple,
        )
        # Built like the others, but not in use yet.
        new = Models({})
        new._providers = {name: provider}
        new._known = {}
        if "models" in settings:
            new._add_models(name, settings)
        else:
            new._known = {
                key: replace(
                    model,
                    base_url=provider.base_url,
                    key_variable=provider.key_variable,
                    api=provider.api,
                    _stream_simple=stream_simple,
                    _has_registered_address=provider._has_registered_address,
                )
                for key, model in known.items()
                if model.provider == name
            }

        def add() -> None:
            self._providers |= new._providers
            others = {k: m for k, m in self._known.items() if m.provider != name}
            self._known = others | new._known

        return add

    def compaction(self, model: Model) -> CompactionSettings:
        """As in pi, each value is that of the model, else the general one or the default.

        But less for a small model. With pi's numbers one with a context of 32,000 tokens
        would be summarized again before every answer, and one with 16,000 never.
        """
        given: _Compaction = {
            **self._compaction,
            **self._compaction_overrides.get(f"{model.provider}/{model.id}", {}),
        }
        settings: CompactionSettings = {
            "enabled": self._compacts,
            "reserveTokens": RESERVE_TOKENS,
            "keepRecentTokens": KEEP_RECENT_TOKENS,
            **given,
        }
        if window := model.context_window:
            reserve = settings["reserveTokens"]
            if "reserveTokens" not in given or reserve >= window:
                settings["reserveTokens"] = min(reserve, window // 2)
            settings["keepRecentTokens"] = min(
                settings["keepRecentTokens"],
                int(compaction_point(settings, window)) // 2,
            )
        return settings

    def known(self) -> list[Model]:
        return list(self._known.values())

    def renewed(self, model: Model) -> Model:
        """The model as its provider has it now."""
        if model.provider not in self._providers:
            # A reload can take it away.
            raise ModelNotFoundError(
                f"The provider {model.provider!r} is gone since the last reload, so its "
                f"model {model.id} cannot be used. Bring back the extension or setting "
                "that adds it and reload, or choose another model."
            )
        return self._model(model.provider, model.id)

    def _add_models(self, provider: str, settings: dict[str, object]) -> None:
        where = f"providers.{provider}.models"
        models = settings.get("models", [])
        if not isinstance(models, list):
            raise SettingsError(f"{where} must be a list.")
        for index, value in enumerate(models):
            entry = _object(value, f"{where}[{index}]")
            id_ = entry.get("id")
            if not (isinstance(id_, str) and id_):
                raise SettingsError(f'{where}[{index}] needs an "id".')
            model = self._model(provider, id_)
            place = f"{where} {id_}"
            if "contextWindow" in entry:
                window = _count(entry["contextWindow"], f"{place}: contextWindow")
                model = replace(model, context_window=window)
            if "maxTokens" in entry:
                limit = _count(entry["maxTokens"], f"{place}: maxTokens")
                model = replace(model, max_tokens=limit)
            if "cost" in entry:
                model = replace(model, cost=_cost(entry["cost"], f"{place}: cost"))
            if "reasoning" in entry:
                reasoning = entry["reasoning"]
                if not isinstance(reasoning, bool):
                    raise SettingsError(f"{place}: reasoning must be true or false.")
                model = replace(model, reasoning=reasoning)
            if "input" in entry:
                if entry["input"] not in (["text"], ["text", "image"]):
                    raise SettingsError(
                        f'{place}: input must be ["text"] or ["text", "image"].'
                    )
                has_images = entry["input"] == ["text", "image"]
                model = replace(
                    model, input=("text", "image") if has_images else ("text",)
                )
            self._known[provider, id_] = model

    def _model(self, provider: str, id_: str) -> Model:
        known = self._known.get((provider, id_))
        return known or replace(self._providers[provider], id=id_)

    def default(self) -> Model:
        provider = _text(self._settings, "defaultProvider")
        model = _text(self._settings, "defaultModel")
        if provider and not model:
            raise SettingsError("defaultProvider is set, so defaultModel must be too.")
        if not model:
            return self.find("anthropic/claude-opus-5-6")
        try:
            return self.find(f"{provider}/{model}" if provider else model)
        except ModelNotFoundError as error:
            raise SettingsError(
                f"The default model in the settings cannot be used. {error}"
            ) from None

    def find(self, name: str) -> Model:
        """Find `provider/id`, or the ID alone of a model that is known.

        A provider may have models that are not known, so there any ID is accepted.
        """
        if exact := [m for m in self._known.values() if f"{m.provider}/{m.id}" == name]:
            return exact[0]
        matches = [model for model in self._known.values() if model.id == name]
        if len(matches) == 1:
            return matches[0]
        if matches:
            options = " or ".join(f"{model.provider}/{name}" for model in matches)
            raise ModelNotFoundError(
                f"Several providers have a model {name}. Use {options}."
            )
        # The name of a provider and the ID of a model can both contain a slash.
        providers = [p for p in self._providers if name.startswith(f"{p}/")]
        provider = max(providers, key=len, default="")
        if id_ := name.removeprefix(f"{provider}/") if provider else "":
            return self._model(provider, id_)
        near = self._nearest(name)
        hint = f"Did you mean {' or '.join(near)}? " if near else ""
        raise ModelNotFoundError(
            f"Model {name!r} is not known. {hint}Write it as provider/model, where the "
            f"provider is one of: {', '.join(self._providers)}. Other providers can "
            "be added in the settings, or by an extension: load it with -e, or with "
            "extensions= in the SDK."
        )

    def _nearest(self, name: str) -> list[str]:
        """Up to three known models that have most of the name in them, in its order."""

        def likeness(known: str) -> float:
            # Not the ratio, because `haiku` is a small part of the name that it means.
            blocks = SequenceMatcher(
                None, name.casefold(), known.casefold()
            ).get_matching_blocks()
            return sum(block.size for block in blocks) / max(1, len(name))

        found = {
            known: likeness(known)
            for known in (f"{model.provider}/{model.id}" for model in self.known())
        }
        near = [known for known in found if found[known] >= NEAR]
        return sorted(near, key=lambda known: -found[known])[:3]


def load_settings() -> dict[str, object]:
    """Read the user's settings, `~/.ppi/settings.json`. Without a file they are empty."""
    return user_settings([])


def user_settings(warnings: list[str]) -> dict[str, object]:
    path = Path.home() / ".ppi" / "settings.json"
    try:
        return _read_settings(path, {}, warnings)
    except (FileNotFoundError, NotADirectoryError):
        return {}


def project_settings(
    settings: Mapping[str, object], path: Path, warnings: list[str]
) -> dict[str, object]:
    """The settings of the user, with those in the file of a project on top."""
    try:
        return _read_settings(path, settings, warnings)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise SettingsError(f"Could not use {path}: {error}") from error


def _read_settings(
    path: Path, base: Mapping[str, object], warnings: list[str]
) -> dict[str, object]:
    try:
        given = _object(json.loads(path.read_text(encoding="utf-8")), "The settings")
        settings = _merged(base, given)
        Models(settings)
        # They are only used once a model is chosen, when the file is not known any more.
        for name in ("defaultProvider", "defaultModel"):
            _text(settings, name)
        enabled_extensions(settings)
        warnings += misspelled(given, str(path))
    except (FileNotFoundError, NotADirectoryError):
        raise
    except RecursionError:
        raise SettingsError(f"Could not use {path}: it is nested too deeply.") from None
    except (OSError, ValueError, PpiError) as error:
        raise SettingsError(f"Could not use {path}: {error}") from error
    return settings


def _merged(base: Mapping[str, object], given: dict[str, object]) -> dict[str, object]:
    """As in pi, objects are merged, and all else is replaced, also lists."""
    result = dict(base)
    for name, value in given.items():
        old = result.get(name)
        if isinstance(old, dict) and isinstance(value, dict):
            value = _merged(old, value)
        result[name] = value
    return result


def _provider(
    name: str,
    value: object,
    provider: Model,
    *,
    by_extension: bool = False,
    stream_simple: "StreamFunction | None" = None,
) -> Model:
    """What the value makes of a provider."""
    where = f"providers.{name}"
    settings = _object(value, where)
    api = settings.get("api", provider.api)
    accepted = ["openai-completions", "openai-responses"]
    if name == "anthropic":
        accepted = ["anthropic-messages"]
    elif by_extension:
        accepted.append("anthropic-messages")
    if stream_simple:
        api = settings.get("api")
        if not (isinstance(api, str) and api):
            raise SettingsError(
                f"{where}.api must name the protocol that stream_simple speaks, such as "
                f'"{name}-chat". The session records it with each answer.'
            )
    elif not (isinstance(api, str) and api in accepted):
        options = " or ".join(f'"{option}"' for option in accepted)
        raise SettingsError(f"{where}.api must be {options}.")
    base_url = settings.get("baseUrl", provider.base_url)
    if not isinstance(base_url, str):
        raise SettingsError(f"{where}.baseUrl must be text.")
    if base_url or not stream_simple:
        check_address(base_url, f"{where}.baseUrl")
    provider = replace(
        provider,
        base_url=base_url.rstrip("/"),
        api=api,
        _stream_simple=stream_simple,
        _has_registered_address=by_extension and "baseUrl" in settings,
    )
    if "apiKey" in settings:
        key = settings["apiKey"]
        # Never quote the value: it may be a key.
        if not (isinstance(key, str) and re.fullmatch(r"\$[A-Za-z_]\w*", key)):
            raise SettingsError(
                f"{where}.apiKey must name an environment variable that holds the "
                'key, such as "$MY_API_KEY". Leave it out if no key is needed.'
            )
        provider = replace(provider, key_variable=key[1:])
    return provider


def _object(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise SettingsError(f"{where} must be a JSON object.")
    return {str(key): item for key, item in value.items()}


def _text(settings: dict[str, object], name: str) -> str | None:
    value = settings.get(name)
    if value is None or isinstance(value, str):
        return value
    raise SettingsError(f"{name} must be text.")


def _count(value: object, where: str) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    raise SettingsError(f"{where} must be a whole number of tokens above zero.")


class _Compaction(TypedDict, total=False):
    """What the settings say about compaction, for all models or for one."""

    reserveTokens: int
    keepRecentTokens: int
    thresholdPercent: float


def _compaction(value: object, where: str) -> _Compaction:
    settings = _object(value, where)
    result: _Compaction = {}
    for name in ("reserveTokens", "keepRecentTokens"):
        if name in settings:
            count = settings[name]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise SettingsError(
                    f"{where}.{name} must be a whole number of tokens, zero or more."
                )
            result[name] = count
    if "thresholdPercent" in settings:
        percent = settings["thresholdPercent"]
        if isinstance(percent, bool) or not (
            isinstance(percent, int | float) and 0 < percent < 100
        ):
            raise SettingsError(
                f"{where}.thresholdPercent must be a number above 0 and below 100, "
                "such as 70."
            )
        result["thresholdPercent"] = percent
    return result


def _retry(value: object) -> _Retry:
    """What the settings say about retries. What is left out is added when it is used.

    Other keys, such as pi's `provider`, are not read.
    """
    settings = _object(value, "retry")
    result: _Retry = {}
    enabled = settings.get("enabled", True)
    if not isinstance(enabled, bool):
        raise SettingsError("retry.enabled must be true or false.")
    result["enabled"] = enabled
    for name in ("maxRetries", "baseDelayMs", "maxAgentDelayMs"):
        if name in settings:
            number = settings[name]
            if isinstance(number, bool) or not (
                isinstance(number, int | float)
                and number >= 0
                and math.isfinite(number)
            ):
                raise SettingsError(f"retry.{name} must be a number, zero or more.")
            # As in pi, where `attempt > maxRetries` ends the retries: 2.5 allows two.
            result[name] = math.floor(number)
    return result


def compaction_point(settings: CompactionSettings, window: int) -> float:
    """The conversation is compacted once it has more tokens than this."""
    if "thresholdPercent" in settings:
        return window * settings["thresholdPercent"] / 100
    return window - settings["reserveTokens"]


def _cost(value: object, where: str) -> ModelCost:
    settings = _object(value, where)
    result: ModelCost = {**_prices(settings, where)}
    if "tiers" in settings:
        tiers = settings["tiers"]
        if not isinstance(tiers, list):
            raise SettingsError(f"{where}.tiers must be a list.")
        result["tiers"] = []
        for index, item in enumerate(tiers):
            place = f"{where}.tiers[{index}]"
            tier = _object(item, place)
            above = _count(tier.get("inputTokensAbove"), f"{place}.inputTokensAbove")
            prices = _prices(tier, place)
            result["tiers"].append({**prices, "inputTokensAbove": above})
    return result


def _prices(settings: dict[str, object], where: str) -> Rates:
    prices = []
    for name in ("input", "output", "cacheRead", "cacheWrite"):
        price = settings.get(name)
        if isinstance(price, bool) or not (
            isinstance(price, int | float) and 0 <= price <= 1_000_000
        ):
            raise SettingsError(
                f"{where}.{name} must be a price in USD per million tokens, "
                "from 0 to 1,000,000."
            )
        prices.append(price)
    return _rates(*prices)


def cost(
    model: Model, input_: int, output: int, cache_read: int, cache_write: int
) -> Cost:
    """What a request cost in USD, or zero if the prices are not known."""
    if not math.isfinite(input_ + output + cache_read + cache_write):
        # Python reads NaN and Infinity, but neither a session nor JSON mode can hold them.
        raise ValueError("it reports a usage that is not a number")
    if model.cost is None:
        return {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0}
    rates: Rates = model.cost
    reached = -1
    for tier in model.cost.get("tiers", []):
        if input_ + cache_read + cache_write > tier["inputTokensAbove"] > reached:
            rates, reached = tier, tier["inputTokensAbove"]
    # In pi's order of operations, so that both write the same number.
    parts = {
        "input": rates["input"] / 1e6 * input_,
        "output": rates["output"] * output / 1e6,
        "cacheRead": rates["cacheRead"] / 1e6 * cache_read,
        "cacheWrite": rates["cacheWrite"] * cache_write / 1e6,
    }
    return {
        "input": parts["input"],
        "output": parts["output"],
        "cacheRead": parts["cacheRead"],
        "cacheWrite": parts["cacheWrite"],
        "total": sum(parts.values()),
    }


def count(value: object) -> int | None:
    """A number of tokens as a provider reports it, or None if it cannot be one.

    The counts are only for the display, the cost and compaction, so an odd one must not
    cost the answer. Some servers send them as text.
    """
    if isinstance(value, str) and value.isdecimal() and len(value) <= 15:
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    # Beyond the limit, the cost could not be computed. NaN is not within it either.
    return int(value) if 0 <= value < 1e15 and value == int(value) else None


def fields(value: object) -> Mapping[str, object]:
    """Those of an object that a provider sent, or none if it is something else."""
    return value if isinstance(value, Mapping) else {}


def check_level(level: object) -> None:
    levels = get_args(ThinkingLevel)
    if level not in (None, *levels):
        raise ValueError(
            f"thinking_level must be one of {', '.join(levels)}, not {level!r}"
        )


def is_known(name: str) -> bool:
    provider, _, id_ = name.partition("/")
    return id_ in _TABLE.get(provider, {})


def usable_level(
    model: Model, level: ThinkingLevel, *, is_chosen: bool
) -> ThinkingLevel:
    """The level to ask the model for, if this one is wanted.

    As in pi, it is the next higher one if the model does not have this one, and "off" for
    an unknown model unless the user chose a level: many servers refuse to be asked.
    """
    if not model.reasoning:
        return "off"
    if not model.is_known:
        if not is_chosen:
            return "off"
        has_level = level != "minimal" or model.api != "anthropic-messages"
    else:
        has_level = level not in ("off", "minimal") or (
            level == "off" and model.id in _CAN_ANSWER_WITHOUT_THINKING
        )
    return level if has_level else "low"


def thinking_levels(model: Model) -> tuple[ThinkingLevel, ...]:
    """The levels that the model takes, in the order of `ThinkingLevel`.

    As in pi, these are the ones to offer. A model that cannot be asked to think only
    takes "off".
    """
    return tuple(
        level
        for level in get_args(ThinkingLevel)
        if usable_level(model, level, is_chosen=True) == level
    )


def total_usage(usages: Iterable[Usage]) -> Usage:
    total: Usage = {
        "input": 0,
        "output": 0,
        "cacheRead": 0,
        "cacheWrite": 0,
        "totalTokens": 0,
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "total": 0},
    }
    for usage in usages:
        for name in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
            total[name] += usage[name]
        for name in ("input", "output", "cacheRead", "cacheWrite", "total"):
            total["cost"][name] += usage["cost"][name]
    return total


def for_model(messages: list[Message], model: Model) -> list[Message]:
    """The conversation as this model can take it, where others wrote parts of it.

    As in pi, only its author gets thinking back, and the IDs of tool calls are changed
    if the API would refuse them. Unlike in pi, so are the names that a model made up.
    A model that cannot read images gets a note instead.
    """
    declared = {
        tool["name"]
        for message in messages
        if message["role"] == "system"
        for tool in message.get("toolsAdded", [])
    }
    result: list[Message] = []
    is_foreign = False
    api = ""
    for message in messages:
        if "image" not in model.input and (
            message["role"] == "user" or message["role"] == "toolResult"
        ):
            what = "image" if message["role"] == "user" else "tool image"
            note = f"({what} omitted: model does not support images)"
            message = message.copy()
            message["content"] = with_note(message["content"], note)
        if message["role"] == "assistant":
            author = (message["api"], message["provider"], message["model"])
            is_foreign = author != (model.api, model.provider, model.id)
            api = message["api"]
            message = message.copy()
            content = message["content"]
            message["content"] = []
            for block in content:
                if block["type"] == "toolCall":
                    block = block.copy()
                    block["id"] = _sent_id(block["id"], api, model, is_foreign)
                    if block["name"] not in declared:
                        name = re.sub("[^a-zA-Z0-9_-]", "_", block["name"])[:64]
                        block["name"] = name or "unnamed"
                if block["type"] == "text" and is_foreign:
                    block: TextContent = {"type": "text", "text": block["text"]}
                if block["type"] != "thinking" or not is_foreign:
                    message["content"].append(block)
        elif message["role"] == "toolResult":
            # Results follow the answer that asked for them.
            message = message.copy()
            id_ = message["toolCallId"]
            message["toolCallId"] = _sent_id(id_, api, model, is_foreign)
        result.append(message)
    return result


def with_note(content: list[Content], note: str) -> list[Content]:
    """The content without its images. As in pi, one note stands for all in a row."""
    result: list[Content] = []
    for block in content:
        if block["type"] == "image":
            block: TextContent = {"type": "text", "text": note}
            if result[-1:] == [block]:
                continue
        result.append(block)
    return result


def joined_text(content: list[Content]) -> str:
    """The text of a tool's result."""
    return "\n".join(block["text"] for block in content if block["type"] == "text")


def images_in(content: list[Content]) -> list[ImageContent]:
    return [block for block in content if block["type"] == "image"]


def data_url(image: ImageContent) -> str:
    return f"data:{image['mimeType']};base64,{image['data']}"


def _sent_id(id_: str, api: str, model: Model, is_foreign: bool) -> str:
    """The ID as the API takes it, also if a session file has an impossible one."""
    own = _own_id(id_, api)
    if is_foreign:
        return _call_id(own, model)
    if model.api == "openai-completions" or model._stream_simple:
        # Only OpenAI has a rule. The other servers accept what they gave.
        return id_
    return _call_id(own, model) + id_.removeprefix(own)


def _own_id(id_: str, api: str) -> str:
    """The ID of the call, without that of its item, which the Responses API adds."""
    return id_.split("|")[0] if api == "openai-responses" else id_


def _call_id(id_: str, model: Model) -> str:
    is_chat = model.api == "openai-completions"
    if re.fullmatch("[^|]{1,40}" if is_chat else "[a-zA-Z0-9_-]{1,64}", id_):
        return id_
    return _short_id(id_)


def _short_id(id_: str) -> str:
    # Unlike pi's, it always ends in a hash, so that two IDs never become the same one.
    digest = hashlib.sha256(id_.encode(errors="surrogatepass")).hexdigest()[:8]
    return re.sub("[^a-zA-Z0-9_-]", "_", id_)[:31] + "_" + digest


def with_unique_ids(answer: AgentMessage, earlier: list[AgentMessage]) -> AgentMessage:
    """Give each tool call an ID that no other call has, here or in any request."""
    if answer["role"] != "assistant":
        return answer
    used: set[str] = set()
    for message in earlier:
        if message["role"] == "assistant":
            for block in message["content"]:
                if block["type"] == "toolCall":
                    own = _own_id(block["id"], message["api"])
                    used |= {own, _short_id(own)}
    return unique_ids(answer, used)


def unique_ids(answer: AssistantMessage, used: set[str]) -> AssistantMessage:
    """Replace the IDs of tool calls that are in `used`, and add all of them to it."""
    answer = answer.copy()
    content = answer["content"]
    answer["content"] = []
    for block in content:
        if block["type"] == "toolCall":
            block = block.copy()
            own = _own_id(block["id"], answer["api"])
            if not own or own in used:
                own = block["id"] = f"call_{uuid4().hex[:24]}"
            used |= {own, _short_id(own)}
        answer["content"].append(block)
    return answer


def input_tokens(messages: Iterable[AgentMessage]) -> int:
    """About how many tokens the conversation has, by pi's rule."""
    total = 0
    for message in messages:
        if message["role"] == "assistant" and message["usage"]["totalTokens"]:
            # What the provider counted last includes everything before it.
            total = message["usage"]["totalTokens"]
        else:
            total += estimated_tokens(message)
    return total


def estimated_tokens(message: AgentMessage) -> int:
    """An estimate: four characters are about one token."""
    tools = 0
    images: list[ImageContent] = []
    if message["role"] == "system":
        texts = [text for text in message["sections"].values() if text]
        if declared := message.get("toolsAdded"):
            # Rounded up on its own, as in pi.
            tools = (len(_compact(declared)) + 3) // 4
    elif message["role"] == "assistant":
        texts = [
            block["name"] + _compact(block["arguments"])
            if block["type"] == "toolCall"
            else block["thinking"]
            if block["type"] == "thinking"
            else block["text"]
            for block in message["content"]
        ]
    else:
        texts = [b["text"] for b in message["content"] if b["type"] == "text"]
        images = images_in(message["content"])
    return tools + sum(map(image_tokens, images)) + (sum(map(len, texts)) + 3) // 4


def request_size(
    messages: Iterable[AgentMessage], sent: Iterable[AgentMessage], removed: int
) -> int:
    """About how many tokens a request has if `context` handlers make `sent` of `messages`.

    `removed` is what they take out beyond what they took out of the request that the
    provider counted last, because its count never had that. It is negative if they add.
    """
    return max(input_tokens(messages) - removed, sum(map(estimated_tokens, sent)))


def output_limit(
    limit: int, window: int | None, messages: list[Message], size: int | None = None
) -> int:
    """Lower the limit to the room that the input leaves, by pi's rule.

    `size` is how many tokens the input has, if that is known better than `input_tokens`
    can tell from `messages`: see `request_size`.
    """
    if window is None:
        return limit
    input_ = input_tokens(messages) if size is None else size
    room = window - input_ - max(4096, math.ceil(input_ * 0.15))
    if room < 32_768:
        room = min(32_768, window - input_ - 4096)
    return min(limit, max(1, room))


def _compact(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
