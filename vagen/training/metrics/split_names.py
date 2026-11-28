"""Name validation metrics by split.

verl names every validation metric ``val-core/<data_source>/...`` or
``val-aux/<data_source>/...``. Data sources ending in ``_test`` / ``_dev`` are moved
to a split prefix instead:

    val-core/sokoban_test/reward/mean@1      -> test/sokoban/reward/mean@1
    val-aux/sokoban_dev/traj_success/mean@1  -> dev/sokoban/traj_success/mean@1

Other keys are left alone. A rename that would collide keeps the verl name.
"""
from __future__ import annotations

from typing import Optional, Tuple

SPLITS = ("dev", "test")
VAL_SECTIONS = ("val-core", "val-aux")


def split_of(data_source: str) -> Optional[Tuple[str, str]]:
    """``"sokoban_test"`` -> ``("test", "sokoban")``; ``None`` when there is no split suffix."""
    for split in SPLITS:
        suffix = "_" + split
        if data_source.endswith(suffix) and len(data_source) > len(suffix):
            return split, data_source[: -len(suffix)]
    return None


def rename_val_metrics(metrics: dict) -> dict:
    """Return ``metrics`` with split-tagged validation keys renamed."""
    out = {}
    renamed = {}
    for key, value in metrics.items():
        parts = key.split("/")
        if len(parts) >= 3 and parts[0] in VAL_SECTIONS:
            split = split_of(parts[1])
            if split is not None:
                renamed[key] = "/".join([split[0], split[1], *parts[2:]])
                continue
        out[key] = value
    targets = list(renamed.values())
    for key, new in renamed.items():
        if new in out or targets.count(new) > 1:
            out[key] = metrics[key]
        else:
            out[new] = metrics[key]
    return out


def parse_val_metric(key: str) -> Optional[Tuple[str, str, Tuple[str, ...]]]:
    """``(section, data_source, rest)`` for a validation key in either naming, else None.

    ``val-core/sokoban_dev/reward/mean@1`` -> ``("val-core", "sokoban_dev", ("reward", "mean@1"))``
    ``dev/sokoban/reward/mean@1``          -> ``("dev", "sokoban_dev", ("reward", "mean@1"))``
    """
    parts = key.split("/")
    if len(parts) < 3:
        return None
    if parts[0] in VAL_SECTIONS:
        return parts[0], parts[1], tuple(parts[2:])
    if parts[0] in SPLITS:
        return parts[0], f"{parts[1]}_{parts[0]}", tuple(parts[2:])
    return None


def is_test_source(data_source: str) -> bool:
    split = split_of(data_source)
    return split is not None and split[0] == "test"
