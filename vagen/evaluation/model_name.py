"""Name a model for its rollout directory: ``${model_name:${backends.openrouter.model}}``.

Rollouts are keyed on (env, seed, tag, model) and resume skips completed ones, so two
checkpoints must never share a dump directory. ``basename`` is not enough: every verl
checkpoint ends in ``.../actor/huggingface``. The run name and step are used instead.
"""
from __future__ import annotations

import os
import re

_CHECKPOINT_DIRS = {"checkpoints", "checkpoint", "verl_checkpoints", "verl_checkpoint"}


def model_name(path: str) -> str:
    path = str(path).rstrip("/")
    steps = re.findall(r"global_step_\d+|best_actor", path)
    if not steps:
        # A hub id is not a path: `/` would open a directory level under rollouts/.
        return os.path.basename(path) if os.path.isdir(path) else path.replace("/", "_")
    step = steps[-1]
    head = re.sub(rf"/{step}(/.*)?$", "", path, count=1)
    exp = head.rsplit("/", 1)[-1]
    if exp in _CHECKPOINT_DIRS:  # .../<run>/verl_checkpoints/<step>
        exp = head.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    if exp == path:
        exp = ""
    return f"{exp}-{step}" if exp else step
