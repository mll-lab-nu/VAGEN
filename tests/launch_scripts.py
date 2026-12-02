"""Run an example training script with python3/curl stubbed out and read what it launches.

Tests check the arguments a script really passes, merged over vagen_multiturn.yaml,
rather than grepping the script text -- so a script may be written any way that works.
"""
from __future__ import annotations

import functools
import glob
import os
import subprocess
import tempfile

from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPTS = sorted(glob.glob(os.path.join(ROOT, "examples/train/*/*.sh")))
SHARED_CONFIG = os.path.join(ROOT, "vagen/configs/vagen_multiturn.yaml")

_STUB_PYTHON = """#!/bin/sh
for a in "$@"; do printf 'ARG %s\\n' "$a"; done
env | sed 's/^/ENV /'
"""


def run_script(script, env=None, args=()):
    """Return (returncode, argv, environment, stderr) of the script's python3 call."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, body in (("python3", _STUB_PYTHON), ("curl", "#!/bin/sh\nexit 0\n")):
            path = os.path.join(tmp, name)
            with open(path, "w") as f:
                f.write(body)
            os.chmod(path, 0o755)
        e = {"PATH": f"{tmp}:{os.environ['PATH']}", "HOME": tmp, "START_JUDGE": "0"}
        e.update(env or {})
        p = subprocess.run(["bash", script, *args], env=e, capture_output=True, text=True)
    argv = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ARG ")]
    environ = dict(ln[4:].split("=", 1) for ln in p.stdout.splitlines()
                   if ln.startswith("ENV ") and "=" in ln)
    return p.returncode, argv, environ, p.stderr


@functools.lru_cache(maxsize=None)
def launch(script):
    """(overrides, environment) the script passes by default; overrides keyed without `+`."""
    rc, argv, environ, err = run_script(script)
    assert rc == 0, f"{script} failed:\n{err}"
    assert argv[:2] == ["-m", "vagen.training.main"], argv[:2]
    overrides = {}
    for a in argv[2:]:
        if "=" in a and not a.startswith("~"):
            key, value = a.split("=", 1)
            overrides[key.lstrip("+")] = value
    return overrides, environ


def _flat(node, prefix=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _flat(v, f"{prefix}{k}.")
    else:
        yield prefix[:-1], node


@functools.lru_cache(maxsize=None)
def shared_defaults():
    """vagen_multiturn.yaml flattened, values unresolved (interpolations stay strings)."""
    cfg = OmegaConf.to_container(OmegaConf.load(SHARED_CONFIG), resolve=False)
    cfg.pop("hydra", None)
    cfg.pop("defaults", None)
    return {k: str(v) for k, v in _flat(cfg)}


def effective(script):
    """Flat key -> value: shared defaults overridden by what the script passes."""
    merged = dict(shared_defaults())
    merged.update(launch(script)[0])
    return merged


def as_int(script, key):
    value = effective(script).get(key)
    return None if value in (None, "None", "null") else int(value)


def data_yamls(script, key=None):
    """Absolute paths of the data yamls the script loads (train and val, or just `key`)."""
    overrides = launch(script)[0]
    out = []
    for k in ([key] if key else ["data.train_files", "data.val_files"]):
        value = overrides.get(k)
        if value is None:
            continue
        for item in value.strip("[]").split(","):
            item = item.strip().strip("'\"")
            if item:
                out.append(item if os.path.isabs(item) else os.path.join(ROOT, item))
    return out
