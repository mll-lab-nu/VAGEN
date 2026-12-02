"""`vagen/evaluation/model_name.py`, which decides where an eval writes its results.

The dump directory carries the model name, and summary.json is per-directory. Two
checkpoints that derive the same name therefore land in one directory and the second
overwrites the first's summary -- reporting one checkpoint's numbers under the other's
name, exit 0, nothing in the output saying so.

Every launcher got this wrong in one of two ways: `basename`, which is the literal string
`huggingface` for every verl checkpoint, or a hardcoded constant. It is shell, so nothing
in the suite could have caught either. The name is now derived in Python, by the
`${model_name:...}` resolver every eval config uses for experiment.dump_dir.
"""

from __future__ import annotations

import os
import subprocess

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _model_name(path: str) -> str:
    from vagen.evaluation.model_name import model_name

    return model_name(path)


@pytest.mark.parametrize("path,expected", [
    # What trainer.default_local_dir produces, and what docs/evaluation.md points at.
    ("exps/p/sokoban_default_gae/verl_checkpoints/global_step_200/actor/huggingface",
     "sokoban_default_gae-global_step_200"),
    # ★ The best-validating actor. docs/evaluation.md names this directory too, and it has
    # no step number -- so matching only `global_step_` sent every run's best actor to the
    # same `huggingface` dump directory.
    ("exps/p/sokoban_default_gae/verl_checkpoints/best_actor/actor/huggingface",
     "sokoban_default_gae-best_actor"),
    # verl's own default layout: checkpoints/<project>/<exp>/<step>/..., no `verl_` prefix
    # and one level shallower. Without the `checkpoints` case the run name is lost and two
    # different runs' step 400 collide.
    ("checkpoints/proj/run_y/global_step_400/actor/huggingface", "run_y-global_step_400"),
    ("/abs/checkpoints/proj/run_z/best_actor/actor/huggingface", "run_z-best_actor"),
    ("/a/exps/run_x/verl_checkpoints/global_step_400/actor/huggingface/",
     "run_x-global_step_400"),
    # A hub id is not a path: `/` would open a directory level under rollouts/.
    ("Qwen/Qwen2.5-VL-3B-Instruct", "Qwen_Qwen2.5-VL-3B-Instruct"),
])
def test_the_dump_directory_name_distinguishes_two_checkpoints(path, expected):
    assert _model_name(path) == expected


def test_two_checkpoints_of_one_run_never_share_a_name():
    """The property, stated directly -- the parametrized cases are how it is spelled today."""
    base = "exps/p/my_run/verl_checkpoints"
    names = {_model_name(f"{base}/{c}/actor/huggingface")
             for c in ("global_step_100", "global_step_200", "best_actor")}
    assert len(names) == 3, f"two checkpoints collapsed to one dump directory: {names}"


def test_a_local_directory_keeps_its_own_name(tmp_path):
    d = tmp_path / "my-local-model"
    d.mkdir()
    assert _model_name(str(d)) == "my-local-model"


def test_every_eval_config_names_its_dump_directory_after_the_model():
    """★ The original sglang launchers hardcoded a constant, so every checkpoint scored
    through them landed in one directory. Every config now derives it from the model."""
    import glob

    from vagen.evaluation.cli import _load_config

    configs = sorted(glob.glob(os.path.join(_ROOT, "examples/evaluate/*/config*.yaml")))
    assert configs, "no eval configs found; the glob is wrong, not the repo empty"
    ckpt = "/x/exps/p/run1/verl_checkpoints/global_step_200/actor/huggingface"
    for path in configs:
        cfg = _load_config(path, [f"backends.openrouter.model={ckpt}"])
        assert cfg.experiment.dump_dir.endswith("/run1-global_step_200"), path
