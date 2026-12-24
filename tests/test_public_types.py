"""An application or an extension can name every type that it meets, by importing it."""

import inspect
from collections.abc import Iterator
from typing import (
    Annotated,
    Literal,
    TypeAliasType,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

import ppi


def parts(annotation: object) -> Iterator[object]:
    """The classes and named types that an annotation consists of."""
    if isinstance(annotation, TypeAliasType):
        yield annotation
        yield from parts(annotation.__value__)
        return
    origin = get_origin(annotation)
    if origin is Literal:
        return
    if isinstance(origin, TypeAliasType):
        yield from parts(origin)
    if isinstance(annotation, type):
        yield annotation
    arguments = get_args(annotation)
    for argument in arguments[:1] if origin is Annotated else arguments:
        for each in argument if isinstance(argument, list) else [argument]:
            yield from parts(each)


def hints(value: object) -> dict[str, object]:
    # Some are imported only for the type checker, to avoid a cycle.
    return get_type_hints(value, localns=vars(ppi), include_extras=True)


def annotations(value: object) -> Iterator[object]:
    if not isinstance(value, type):
        if inspect.isfunction(value):
            yield from hints(value).values()
        return
    fields = hints(value)
    yield from (fields[name] for name in fields if not name.startswith("_"))
    if is_typeddict(value):
        return
    for name, member in inspect.getmembers(value):
        # `ppi` makes the objects that need more than their fields to be made.
        if name.startswith("_"):
            continue
        function = member.fget if isinstance(member, property) else member
        if inspect.isfunction(function) and function.__module__.startswith("ppi"):
            yield from hints(function).values()


def test_every_type_of_a_public_signature_can_be_imported() -> None:
    known = {id(getattr(ppi, name)) for name in ppi.__all__}
    missing: set[str] = set()
    for name in ppi.__all__:
        public = getattr(ppi, name)
        found = [public] if isinstance(public, TypeAliasType) else annotations(public)
        for annotation in found:
            for part in parts(annotation):
                module = getattr(part, "__module__", "")
                if module.startswith("ppi") and id(part) not in known:
                    missing.add(f"{getattr(part, '__name__', part)} in {name}")
    assert not missing


def test_all_events_of_a_subscriber_can_be_imported_and_told_from_those_of_handlers() -> (
    None
):
    events = get_args(ppi.AgentEvent.__value__)
    assert len(events) == 16
    for event in events:
        assert getattr(ppi, event.__name__) is event
        assert not event.__name__.endswith("Event")
