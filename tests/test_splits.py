"""Train/dev/test splits, split-named metrics and dev-only best-actor selection.

* train keeps seeds [1, 10000]; sokoban dev is 512 eval-partition seeds >= 40001;
* train/dev/test are seed- and layout-disjoint (every sokoban train yaml);
* val metrics of *_test / *_dev sources are renamed test/... and dev/...; best-actor
  selection reads both namings, selects on dev and never on test;
* the bi-level script's split env vars and their legacy aliases.
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import io
import os
import re
import subprocess
import sys
from multiprocessing import Pool
from types import SimpleNamespace

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SOKO = os.path.join(ROOT, "examples/train/sokoban")
TEST = os.path.join(SOKO, "test_sokoban_vision_sr.yaml")
DEV = os.path.join(SOKO, "dev_sokoban_vision_sr.yaml")
TRAIN = os.path.join(SOKO, "train_sokoban_vision_sr.yaml")


def _spec(path):
    return yaml.safe_load(open(path))["envs"][0]


def _seeds(path):
    spec = _spec(path)
    if spec.get("seed_list") is not None:
        return [int(s) for s in spec["seed_list"]][: int(spec["n_envs"])]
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
    seeds = _seeds(DEV)
    assert seeds[:3] == [40002, 40008, 40014] and seeds[-1] == 43855 and min(seeds) >= 40001


def test_train_dev_test_seeds_are_disjoint_in_every_train_yaml():
    dev, test = set(_seeds(DEV)), set(_seeds(TEST))
    assert not dev & test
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


def _rooms(seeds, partition, band=(1, 5)):
    with Pool(min(32, os.cpu_count() or 4)) as pool:
        return set(pool.map(_room, [(s, partition, list(band)) for s in seeds], chunksize=32))


@pytest.fixture(scope="module")
def held_out():
    return dict(dev=_rooms(_seeds(DEV), "eval"), test=_rooms(_seeds(TEST), "eval"))


def test_dev_layouts_are_disjoint_from_test(held_out):
    assert not held_out["dev"] & held_out["test"]


@pytest.mark.parametrize("name", [os.path.basename(p) for p in _train_yamls()
                                  if "map_partition: train" in open(p).read()])
def test_train_yaml_layouts_are_disjoint_from_dev_and_test(held_out, name):
    path = os.path.join(SOKO, name)
    text = open(path).read()
    band = [int(x) for x in re.search(r"min_solution_steps:\s*\[(\d+),\s*(\d+)\]", text).groups()]
    rooms = _rooms(_seeds(path), "train", band)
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


# ----------------------------------------------------------------- script env vars
SCRIPT = os.path.join(SOKO, "train_bi_level_gae_sr_qwen25vl3b.sh")


def _run_script(tmp_path, env=None, args=()):
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "python3").write_text('#!/bin/sh\nfor a in "$@"; do echo "ARG $a"; done\n')
    (stub / "python3").chmod(0o755)
    e = {"PATH": f"{stub}:{os.environ['PATH']}", "HOME": str(tmp_path),
         "EXPERIMENT_DIR": str(tmp_path / "exp"), "JUDGE_ENV": str(tmp_path)}
    e.update(env or {})
    p = subprocess.run(["bash", SCRIPT, *args], env=e, capture_output=True, text=True)
    argv = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ARG ")]
    return p.returncode, argv, p.stderr


def _val_files(argv):
    return [a for a in argv if a.startswith("data.val_files=")]


def test_script_defaults_train_test_dev_and_select_on_dev(tmp_path):
    rc, argv, err = _run_script(tmp_path)
    assert rc == 0, err
    assert f"data.train_files={SOKO}/train_sokoban_vision_sr.yaml" in argv
    assert _val_files(argv) == [f"data.val_files=[{SOKO}/test_sokoban_vision_sr.yaml,{SOKO}/dev_sokoban_vision_sr.yaml]"]
    assert "+trainer.best_actor_data_source=sokoban_dev" in argv


def test_script_reads_legacy_env_names_and_old_spec_args(tmp_path):
    old_spec_args = ("+trainer.best_actor_data_source=sokoban_dev", "+trainer.best_actor_metric=traj_success")
    rc, argv, err = _run_script(tmp_path, {"EXTRA_VAL_DATA_YAML": "dev_sokoban_vision_sr.yaml",
                                           "VAL_DATA_YAML": "val_sokoban_vision_sr.yaml",
                                           "TRAIN_DATA_YAML": "train_sokoban_vision_sr.yaml"},
                                old_spec_args)
    assert rc == 0, err
    assert _val_files(argv) == [f"data.val_files=[{SOKO}/test_sokoban_vision_sr.yaml,{SOKO}/dev_sokoban_vision_sr.yaml]"]
    assert f"data.train_files={SOKO}/train_sokoban_vision_sr.yaml" in argv
    assert argv.count("+trainer.best_actor_data_source=sokoban_dev") == 1  # not added twice
    rc, argv, err = _run_script(tmp_path, {"DEV_DATA_YAML": "none"})
    assert rc == 0 and _val_files(argv) == [f"data.val_files={SOKO}/test_sokoban_vision_sr.yaml"]


def test_script_refuses_to_select_on_test(tmp_path):
    rc, _, err = _run_script(tmp_path, {"BEST_ACTOR_DATA_SOURCE": "sokoban_test"})
    assert rc != 0 and "never select on the test split" in err
    rc, _, err = _run_script(tmp_path, args=("+trainer.best_actor_data_source=sokoban_test",))
    assert rc != 0 and "never select on the test split" in err


# ----------------------------------------------------------------- all example scripts
ALL_SCRIPTS = sorted(glob.glob(os.path.join(ROOT, "examples/train/*/*.sh")))
TEXT_ONLY_SCRIPTS = {"train_grpo_qwen3_06b_lora_topo_filter_text.sh"}
#: train uses every task/room these loaders can index, so there is no disjoint dev set
NO_DEV_ENVS = ("navigation", "spatial_gym")


@pytest.mark.parametrize("script", ALL_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_every_example_script_has_the_general_settings(script):
    text = open(script).read()
    if os.path.basename(script) not in TEXT_ONLY_SCRIPTS:
        assert "export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}" in text
    assert "FULL_DETERMINISM=${FULL_DETERMINISM:-True}" in text
    for key in ("actor_rollout_ref.rollout.full_determinism", "actor_rollout_ref.actor.fsdp_config.full_determinism",
                "actor_rollout_ref.ref.fsdp_config.full_determinism", "critic.fsdp.full_determinism"):
        assert f'{key}="$FULL_DETERMINISM"' in text, key
    assert not re.search(r"^\s*trainer\.use_v1=True", text, re.M)  # full_determinism is rejected there
    assert not re.search(r"entropy_coeff=0*\.?0*[1-9]", text)
    # validates on test AND dev, selects on dev
    m = re.search(r'data\.val_files="\[\$SCRIPTDIR/(test_[\w.]+\.yaml),\$SCRIPTDIR/(dev_[\w.]+\.yaml)\]"', text)
    if "bi_level" in script:
        env = script.split("/")[-2]
        assert "DEV_DATA_YAML" in text and f"BEST_ACTOR_DATA_SOURCE:-{env}_dev" in text
    elif script.split("/")[-2] in NO_DEV_ENVS:
        assert '++trainer.best_actor_data_source="$BEST_ACTOR_DATA_SOURCE"' in text
    else:
        assert m and m.group(2) == m.group(1).replace("test_", "dev_", 1), script
        assert '++trainer.best_actor_data_source="$BEST_ACTOR_DATA_SOURCE"' in text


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
def test_envs_without_a_disjoint_dev_validate_on_test_only(env):
    d = os.path.join(ROOT, "examples/train", env)
    assert not glob.glob(os.path.join(d, "dev_*.yaml"))
    for script in glob.glob(os.path.join(d, "*.sh")):
        assert re.search(r'data\.val_files="\$SCRIPTDIR/test_[\w.]+\.yaml"', open(script).read()), script


def test_bi_level_script_recipe_args(tmp_path):
    rc, argv, err = _run_script(tmp_path)
    assert rc == 0, err
    assert "actor_rollout_ref.actor.clip_ratio_high=0.28" in argv
    assert "+trainer.best_actor_metric=traj_success" in argv
    rc, argv, err = _run_script(tmp_path, args=("actor_rollout_ref.actor.clip_ratio_high=0.2",))
    assert rc == 0, err
    assert [a for a in argv if "clip_ratio_high" in a] == ["actor_rollout_ref.actor.clip_ratio_high=0.2"]
