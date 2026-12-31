"""Train and test seeds must not overlap, for every example config."""
import glob
import os
import sys
from unittest.mock import MagicMock

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
# The simulators are not needed to pick seeds.
for name in ("ai2thor", "ai2thor.controller", "ai2thor.platform"):
    try:
        __import__(name)
    except ImportError:
        sys.modules[name] = MagicMock()

from datasets import load_dataset

from vagen.env import REGISTERED_ENV
from vagen.env.base.base_env_config import BaseEnvConfig
from vagen.env.create_dataset import create_dataset_from_yaml
from vagen.env.frozenlake import FrozenLakeEnv, FrozenLakeEnvConfig


class OtherConfig(BaseEnvConfig):
    """Stands in for environments whose packages are not installed."""

    def __init__(self, **kwargs):
        super().__init__()

    def config_id(self):
        return "other"


for name in ("navigation", "primitive_skill", "svg", "crossview"):
    REGISTERED_ENV.setdefault(name, {"config_cls": OtherConfig})


def unique_configs():
    """One path per set of seeds: the prompt and the reward do not change them."""
    ignore = ("prompt", "reward", "weight", "render_mode", "device", "max_")
    seen = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "scripts/**/env_config.yaml"), recursive=True)):
        config = yaml.safe_load(open(path)) or {}
        for value in config.values():
            value["env_config"] = {k: v for k, v in value.get("env_config", {}).items() if not any(i in k for i in ignore)}
        if config:
            seen.setdefault(str(config), path)
    return list(seen.values())


def seeds(path):
    if not os.path.exists(path):  # create_dataset writes no file for an empty split
        return []
    rows = [row["extra_info"] for row in load_dataset("parquet", data_files=path, split="train")]
    return [(r["env_name"], str(sorted(r["env_config"].items(), key=str)), r["seed"]) for r in rows]


@pytest.mark.parametrize("path", unique_configs(), ids=lambda p: os.path.relpath(p, os.path.join(ROOT, "scripts")))
def test_train_and_test_seeds_do_not_overlap(path, tmp_path):
    config = yaml.safe_load(open(path))
    unknown = {v["env_name"] for v in config.values()} - set(REGISTERED_ENV)
    if unknown:
        pytest.skip(f"no such environment: {unknown}")
    train, test = create_dataset_from_yaml(path, True, 42, str(tmp_path / "train.parquet"), str(tmp_path / "test.parquet"))
    train, test = seeds(train), seeds(test)
    assert len(train) == sum(v["train_size"] for v in config.values())
    assert len(test) == sum(v["test_size"] for v in config.values())
    assert not set(train) & set(test)


def test_navigation_trains_and_tests_on_different_task_sets():
    # the env picks a task with seed % 60, so different seeds are not enough here
    for path in glob.glob(os.path.join(ROOT, "scripts/**/env_config.yaml"), recursive=True):
        for value in (yaml.safe_load(open(path)) or {}).values():
            if value["env_name"] == "navigation":
                is_train_set = value["env_config"]["eval_set"].endswith("_train")
                assert value["test_size"] == 0 if is_train_set else value["train_size"] == 0, path


def test_frozenlake_seed_fixes_the_map():
    maps = []
    for seed in (3, 3, 4):
        env = FrozenLakeEnv(FrozenLakeEnvConfig(render_mode="text"))
        env.reset(seed=seed)
        maps.append(env.gym_env.desc.tolist())
    assert maps[0] == maps[1] != maps[2]
