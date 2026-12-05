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
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return sanitize_for_json(obj.item(), max_depth=max_depth, _active=_active,
                                     _depth=_depth + 1)
        if isinstance(obj, np.ndarray):
            return sanitize_for_json(obj.tolist(), max_depth=max_depth, _active=_active,
                                     _depth=_depth + 1)
    except ImportError:
        pass
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return _REPLACEMENT
    if not isinstance(obj, (dict, list, tuple, set)):
        if not hasattr(obj, "__dict__"):
            try:
                json.dumps(obj)
                return obj
            except Exception:
                return _REPLACEMENT
        try:
            obj = dict(vars(obj))
        except Exception:
            return _REPLACEMENT

    # Only an object on the current path is a cycle; one shared by two siblings is not.
    _active = set() if _active is None else _active
    if id(obj) in _active:
        return _REPLACEMENT
    _active.add(id(obj))
    try:
        def clean(v):
            return sanitize_for_json(v, max_depth=max_depth, _active=_active, _depth=_depth + 1)
        if isinstance(obj, dict):
            return {k if isinstance(k, str) else str(k): clean(v) for k, v in obj.items()}
        return [clean(x) for x in obj]
    finally:
        _active.discard(id(obj))
