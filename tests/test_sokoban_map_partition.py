from pathlib import Path

import numpy as np
import pytest
import yaml
from gym_sokoban.envs.room_utils import generate_room

from vagen.envs.sokoban.patch_sokoban_env import (
    _room_matches_partition,
    _room_partition_bucket,
    get_shortest_action_path,
)
from vagen.envs.sokoban.sokoban_env import SokobanEnvConfig
from vagen.envs.sokoban.utils.seeding import set_seed


ROOT = Path(__file__).resolve().parents[1]
SOKOBAN = ROOT / "examples/train/sokoban"
TRAIN_CONFIGS = sorted(SOKOBAN.glob("train_sokoban_*.yaml"))
VAL_CONFIGS = sorted(SOKOBAN.glob("test_sokoban_*.yaml"))
DEV_CONFIGS = sorted(SOKOBAN.glob("dev_sokoban_*.yaml"))


def _spec(path):
    spec = yaml.safe_load(path.read_text())["envs"][0]
    if isinstance(spec.get("seed_list"), str):  # `seeds.yaml:<key>`
        file, key = spec["seed_list"].split(":")
        spec["seed_list"] = yaml.safe_load((path.parent / file).read_text())[key]
    return spec


def test_room_partition_is_stable_and_complementary():
    fixed = np.arange(36, dtype=np.uint8).reshape(6, 6) % 3
    state = np.arange(36, dtype=np.uint8).reshape(6, 6) % 7

    bucket = _room_partition_bucket(fixed, state, 4)
    assert bucket == _room_partition_bucket(fixed.copy(), state.copy(), 4)
    assert _room_matches_partition(fixed, state, "train", 4, 0) != (
        _room_matches_partition(fixed, state, "eval", 4, 0)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"map_partition": "unknown"},
        {"map_partition_modulus": 1},
        {"map_partition_modulus": 4, "map_partition_eval_bucket": 4},
        {"map_partition_modulus": 4.5},
        {"map_partition_eval_bucket": 1.5},
        {"map_partition_modulus": "4.5"},
        {"map_partition_eval_bucket": "1.5"},
    ],
)
def test_invalid_map_partition_config_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SokobanEnvConfig(**kwargs)


def test_integral_float_partition_values_are_accepted():
    config = SokobanEnvConfig(
        map_partition_modulus="4",
        map_partition_eval_bucket=1.0,
    )
    assert config.map_partition_modulus == 4
    assert config.map_partition_eval_bucket == 1


def test_train_and_validation_configs_use_complementary_map_partitions():
    assert len(TRAIN_CONFIGS) == len(VAL_CONFIGS) == len(DEV_CONFIGS) > 2
    for path in TRAIN_CONFIGS:
        config = _spec(path)["config"]
        assert config["map_partition"] == "train", path
        assert config["map_partition_modulus"] == 4
        assert config["map_partition_eval_bucket"] == 0

    for path in DEV_CONFIGS:
        config = _spec(path)["config"]
        assert config["map_partition"] == "eval", path
        assert config["map_partition_modulus"] == 4
        assert config["map_partition_eval_bucket"] == 0

    validation_seeds = []
    for path in VAL_CONFIGS:
        spec = _spec(path)
        config = spec["config"]
        assert config["map_partition"] == "eval", path
        assert config["map_partition_modulus"] == 4
        assert config["map_partition_eval_bucket"] == 0
        assert len(spec["seed_list"]) == spec["n_envs"] == 256
        validation_seeds.append(spec["seed_list"])

    assert all(seeds == validation_seeds[0] for seeds in validation_seeds)
    assert len(set(validation_seeds[0])) == 256
    assert set(validation_seeds[0]).isdisjoint(range(1, 10001))


def test_validation_seed_manifest_is_unique_and_in_the_eval_partition():
    seeds = _spec(VAL_CONFIGS[0])["seed_list"]
    fingerprints = set()
    for seed in seeds:
        with set_seed(seed):
            fixed, state, _ = generate_room(
                dim=(6, 6), num_steps=20, num_boxes=1, second_player=False
            )
        assert 1 <= len(get_shortest_action_path(fixed, state, MAX_DEPTH=200)) <= 5
        assert _room_matches_partition(fixed, state, "eval", 4, 0)
        fingerprints.add(fixed.tobytes() + state.tobytes())

    assert len(fingerprints) == 256
