"""Name -> function registries for the pluggable training filters and metrics."""

from typing import Any, Callable


def make_register(registry: dict[str, Any], kind: str) -> Callable:
    """A ``@register(name)`` decorator that refuses to rebind a name to another function."""

    def register(name: str) -> Callable:
        def decorator(fn):
            if registry.get(name, fn) is not fn:
                raise ValueError(f"{kind} {name!r} is already registered")
            registry[name] = fn
            return fn

        return decorator

    return register
