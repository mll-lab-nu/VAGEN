"""JSON serialization for evaluation records."""

import json
import math
from typing import Any

_REPLACEMENT = "not jsonable"


def sanitize_for_json(obj: Any, *, max_depth: int = 1000, _active: set[int] | None = None,
                      _depth: int = 0) -> Any:
    """A copy of ``obj`` that ``json.dumps`` accepts.

    Containers are traversed, other objects fall back to ``vars()``, numpy values to Python
    ones; anything else -- NaN/inf, bytes, cycles, nesting past ``max_depth`` -- becomes
    ``"not jsonable"``. Non-string dict keys are stringified.
    """
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else _REPLACEMENT
    if _depth > max_depth:
        return _REPLACEMENT
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return _REPLACEMENT

    # Track the original object before vars() or tolist() creates a fresh container.
    # Only a reference on the current path is a cycle, not one shared by two siblings.
    _active = set() if _active is None else _active
    identity = id(obj)
    if identity in _active:
        return _REPLACEMENT
    _active.add(identity)
    try:
        def clean(v):
            return sanitize_for_json(v, max_depth=max_depth, _active=_active, _depth=_depth + 1)

        try:
            import numpy as np
        except ImportError:
            np = None
        if np is not None and isinstance(obj, np.generic):
            value = obj.item()
            # longdouble and clongdouble have no lossless native scalar for item().
            if type(value) is type(obj):
                return clean(float(obj)) if isinstance(obj, np.floating) else _REPLACEMENT
            return clean(value)
        if np is not None and isinstance(obj, np.ndarray):
            return clean(obj.tolist())
        if isinstance(obj, (list, tuple, set)):
            return [clean(x) for x in obj]
        if isinstance(obj, dict):
            fields = obj
        else:
            if not hasattr(obj, "__dict__"):
                try:
                    json.dumps(obj)
                    return obj
                except Exception:
                    return _REPLACEMENT
            try:
                fields = dict(vars(obj))
            except Exception:
                return _REPLACEMENT
        return {k if isinstance(k, str) else str(k): clean(v) for k, v in fields.items()}
    finally:
        _active.discard(identity)
