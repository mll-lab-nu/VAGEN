"""Train/dev/test splits, split-named metrics and dev-only best-actor selection.

* train keeps seeds [1, 10000]; sokoban dev (sr) is the 512 consecutive seeds 40001-40512;
* train/dev/test are seed-disjoint, and train layouts are disjoint from dev and test;
* val metrics of *_test / *_dev sources are renamed test/... and dev/...; best-actor
  selection reads both namings, selects on dev and never on test;
* every example script validates on test and dev (where a dev exists) and never selects on test.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import hashlib
import io
import os
import re
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import pytest
import yaml

from launch_scripts import TRAIN_SCRIPTS, data_yamls, effective, run_script

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOKO = os.path.join(ROOT, "examples/train/sokoban")
TEST = os.path.join(SOKO, "test_sokoban_vision_sr.yaml")
DEV = os.path.join(SOKO, "dev_sokoban_vision_sr.yaml")
TRAIN = os.path.join(SOKO, "train_sokoban_vision_sr.yaml")


def _spec(path):
    return yaml.safe_load(open(path))["envs"][0]


def _seed_list(spec, path):
    seeds = spec["seed_list"]
    if isinstance(seeds, str):  # `seeds.yaml:<key>`, resolved like the dataset does
        file, key = seeds.split(":")
        seeds = yaml.safe_load(open(os.path.join(os.path.dirname(path), file)))[key]
    return [int(s) for s in seeds][: int(spec["n_envs"])]


def _seeds(path):
    spec = _spec(path)
    if spec.get("seed_list") is not None:
        return _seed_list(spec, path)
    lo, hi, lim = spec["seed"]
    assert lim == 1 and int(spec["n_envs"]) == hi - lo + 1, path
    return list(range(lo, hi + 1))


def _train_yamls():
    return sorted(glob.glob(os.path.join(SOKO, "train_sokoban_*.yaml")))


# ----------------------------------------------------------------- files and seeds
def test_no_val_named_example_yamls_remain():
    assert not glob.glob(os.path.join(ROOT, "examples/train/*/val_*.yaml"))


def test_dev_is_512_eval_partition_maps_with_the_test_reward_config():
    dev, test = _spec(DEV), _spec(TEST)
    assert dev["n_envs"] == 512 and len(set(_seeds(DEV))) == 512
    assert dev["data_source"] == "sokoban_dev" and test["data_source"] == "sokoban_test"
    assert dev["config"]["map_partition"] == "eval" and test["config"]["map_partition"] == "eval"
    assert dev["config"] == test["config"]
    for k in ("max_turns", "response_length_per_turn", "max_env_response_per_turn"):
        assert dev[k] == test[k]


def test_dev_seeds():
    assert _seeds(DEV) == list(range(40001, 40513))


def test_train_dev_test_seeds_are_disjoint_in_every_train_yaml():
    dev, test = set(_seeds(DEV)), set(_seeds(TEST))
    assert not dev & test
    for path in glob.glob(os.path.join(SOKO, "dev_sokoban_*.yaml")):
        assert not set(_seeds(path)) & test, path
    assert min(dev) >= 40001 and min(test) >= 10001
    assert _seeds(TRAIN) == list(range(1, 10001))
    for path in _train_yamls():
        seeds = set(_seeds(path))
        assert not seeds & dev, path
        assert not seeds & test, path


# ----------------------------------------------------------------- layouts
def _room(args):
    seed, partition, band = args
    sys.path[:0] = [ROOT, os.path.join(ROOT, "verl")]
    from vagen.envs.sokoban.patch_sokoban_env import PatchedSokobanEnv
    import numpy as np

    env = PatchedSokobanEnv(dim_room=(6, 6), max_steps=100, num_boxes=1)
    with contextlib.redirect_stdout(io.StringIO()):
        env.reset(seed=seed, min_solution_steps=band, reset_seed_max_tries=10000,
                  min_solution_bfs_max_depth=200, map_partition=partition, map_partition_modulus=4,
                  map_partition_eval_bucket=0)
    f = np.asarray(env.room_fixed, dtype="<i8")
    s = np.asarray(env.room_state, dtype="<i8")
    return hashlib.sha256(f.tobytes() + s.tobytes()).hexdigest()


@functools.lru_cache(maxsize=None)
def _rooms(seeds, partition, band=(1, 5)):
    with Pool(min(32, os.cpu_count() or 4)) as pool:
        return frozenset(pool.map(_room, [(s, partition, list(band)) for s in seeds], chunksize=32))


@pytest.fixture(scope="module")
def held_out():
    return dict(dev=_rooms(tuple(_seeds(DEV)), "eval"), test=_rooms(tuple(_seeds(TEST)), "eval"))


# dev is a plain consecutive seed range and may repeat test layouts (measured: 91 of its
# 329 distinct rooms); it is only used to pick a checkpoint. Train must stay disjoint.


@pytest.mark.parametrize("name", [os.path.basename(p) for p in _train_yamls()])
def test_train_yaml_layouts_are_disjoint_from_dev_and_test(held_out, name):
    path = os.path.join(SOKO, name)
    config = _spec(path)["config"]
    rooms = _rooms(tuple(_seeds(path)), config["map_partition"], tuple(config["min_solution_steps"]))
    assert not rooms & held_out["dev"], name
    assert not rooms & held_out["test"], name


# ----------------------------------------------------------------- metric names
def test_split_metric_rename():
    from vagen.training.metrics.split_names import rename_val_metrics

    m = {"val-core/sokoban_test/reward/mean@1": 1.0, "val-aux/sokoban_test/traj_success/mean@1": 0.9,
         "val-aux/sokoban_dev/traj_success/mean@1": 0.8, "val-aux/sokoban_dev/first_action_optimal": 0.5,
         "val-aux/sokoban/traj_success/mean@1": 0.7,
         "val-aux/num_turns/mean": 3.0, "actor/entropy": 0.1}
    assert rename_val_metrics(m) == {
        "test/sokoban/reward/mean@1": 1.0, "test/sokoban/traj_success/mean@1": 0.9,
        "dev/sokoban/traj_success/mean@1": 0.8, "dev/sokoban/first_action_optimal": 0.5,
        "val-aux/sokoban/traj_success/mean@1": 0.7,
        "val-aux/num_turns/mean": 3.0, "actor/entropy": 0.1}


class _Cfg(SimpleNamespace):
    def get(self, k, default=None):
        return getattr(self, k, default)


def _trainer(metrics, **trainer):
    from vagen.training.trainer.mixin import VagenV0Mixin

    t = object.__new__(VagenV0Mixin)
    t.config = _Cfg(trainer=_Cfg(**trainer))
    t.metrics = t._vagen_split_metric_names(dict(metrics))
    return t


RAW = {"val-core/sokoban_test/reward/mean@1": 0.9, "val-core/sokoban_dev/reward/mean@1": 0.3,
       "val-aux/sokoban_test/traj_success/mean@1": 0.8, "val-aux/sokoban_dev/traj_success/mean@1": 0.4}


def test_best_actor_selects_on_dev_under_the_new_names():
    t = _trainer(RAW, best_actor_data_source="sokoban_dev", best_actor_metric="traj_success")
    assert "dev/sokoban/traj_success/mean@1" in t.metrics
    assert t._vagen_best_val_score() == pytest.approx(0.4)
    t = _trainer(RAW, best_actor_data_source="sokoban_dev")
    assert t._vagen_best_val_score() == pytest.approx(0.3)
    t = _trainer(RAW, best_actor_data_source="dev", best_actor_metric="traj_success")
    assert t._vagen_best_val_score() == pytest.approx(0.4)


def test_best_actor_never_selects_on_test():
    assert _trainer(RAW, best_actor_data_source="sokoban_test")._vagen_best_val_score() is None
    assert _trainer(RAW, best_actor_data_source="test")._vagen_best_val_score() is None
    # no source named: test is left out, dev remains
    assert _trainer(RAW)._vagen_best_val_score() == pytest.approx(0.3)
    only_test = {k: v for k, v in RAW.items() if "test" in k}
    assert _trainer(only_test)._vagen_best_val_score() is None


def test_split_metric_names_can_be_turned_off():
    t = _trainer(RAW, split_metric_names=False, best_actor_data_source="sokoban_dev")
    assert set(t.metrics) == set(RAW)
    assert t._vagen_best_val_score() == pytest.approx(0.3)


# ----------------------------------------------------------------- example scripts
NO_DEV_ENVS = ("navigation", "spatial_gym")  # train uses every task/room these loaders index


@pytest.mark.parametrize("script", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_every_example_script_validates_on_test_and_dev_and_never_selects_on_test(script):
    cfg = effective(script)
    assert cfg["full_determinism"] == "True" and cfg["trainer.use_v1"] == "False"
    assert not re.search(r"[1-9]", cfg["actor_rollout_ref.actor.entropy_coeff"])
    source = cfg.get("trainer.best_actor_data_source", "")
    assert source != "test" and not source.endswith("_test")
    val = [os.path.basename(p) for p in data_yamls(script, "data.val_files")]
    if script.split("/")[-2] in NO_DEV_ENVS:
        assert len(val) == 1 and val[0].startswith("test_"), val
        # Nothing to select on: a best_actor_data_source would match no validation key and
        # keep no best actor while looking configured, so the script turns selection off.
        assert not source, f"{script}: best_actor_data_source={source!r} with no dev split"
        assert cfg["trainer.save_best_actor"] == "False", script
    else:
        assert len(val) == 2 and val[0].startswith("test_") and val[1] == val[0].replace("test_", "dev_", 1), val
        dev_sources = {s["data_source"] for p in data_yamls(script, "data.val_files")[1:]
                       for s in yaml.safe_load(open(p))["envs"]}
        assert source == "dev" or source in dev_sources, (
            f"{script}: best_actor_data_source={source!r} matches none of {sorted(dev_sources)}")


def _pairs_by_env():
    for d in sorted(glob.glob(os.path.join(ROOT, "examples/train/*/"))):
        if os.path.basename(d.rstrip("/")) in NO_DEV_ENVS:
            continue
        for test in sorted(glob.glob(os.path.join(d, "test_*.yaml"))):
            dev = test.replace("/test_", "/dev_")
            yield test, dev


@pytest.mark.parametrize("test,dev", list(_pairs_by_env()), ids=lambda p: os.path.basename(p))
def test_every_test_yaml_has_a_dev_twin_with_split_data_sources(test, dev):
    assert os.path.exists(dev), dev
    t_specs = yaml.safe_load(open(test))["envs"]
    d_specs = yaml.safe_load(open(dev))["envs"]
    assert len(t_specs) == len(d_specs)
    for t, d in zip(t_specs, d_specs):
        assert t["data_source"].endswith("_test") and d["data_source"] == t["data_source"][:-5] + "_dev"


def _directive_seeds(spec):
    if spec.get("seed_list") is not None:
        return set(int(s) for s in spec["seed_list"][: spec["n_envs"]])
    lo, hi = spec["seed"][0], spec["seed"][1]
    return set(range(lo, hi + 1))


@pytest.mark.parametrize("env,train_seeds", [("frozenlake", range(1, 10001)), ("primitive_skill", range(0, 5000))])
def test_other_env_dev_seeds_are_outside_train_and_test(env, train_seeds):
    d = os.path.join(ROOT, "examples/train", env)
    devs = sorted(glob.glob(os.path.join(d, "dev_*.yaml")))
    assert devs
    for dev in devs:
        stem = os.path.basename(dev)[len("dev_"):]
        train = os.path.join(d, "train_" + stem)
        test = os.path.join(d, "test_" + stem)
        for tr, dv, te in zip(*(yaml.safe_load(open(p))["envs"] for p in (train, dev, test))):
            tr_s, dv_s, te_s = _directive_seeds(tr), _directive_seeds(dv), _directive_seeds(te)
            assert tr_s == set(train_seeds), train
            assert not tr_s & dv_s and not dv_s & te_s, dev
            assert dv["config"] == te["config"], dev


@pytest.mark.parametrize("env", NO_DEV_ENVS)
def test_envs_without_a_disjoint_dev_have_no_dev_yaml(env):
    assert not glob.glob(os.path.join(ROOT, "examples/train", env, "dev_*.yaml"))


def test_command_line_overrides_come_last_so_they_win():
    script = os.path.join(SOKO, "train_bi_level_gae_sr_qwen25vl3b.sh")
    rc, argv, _, err = run_script(script, args=("actor_rollout_ref.actor.clip_ratio_high=0.2",))
    assert rc == 0, err
    assert argv[-1] == "actor_rollout_ref.actor.clip_ratio_high=0.2"
