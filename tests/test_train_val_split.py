"""Train, val and eval must not share a task, for every example config."""
import glob
import json
import os
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
TRAIN = os.path.join(ROOT, "examples/train")
PAIRS = [(p, os.path.join(os.path.dirname(p), os.path.basename(p).replace("train_", "val_", 1)))
         for p in sorted(glob.glob(f"{TRAIN}/*/train_*.yaml"))]
ASSETS = os.path.join(ROOT, "vagen/envs/navigation/assets")


def navigation_tasks(eval_set):
    tasks = json.load(open(f"{ASSETS}/{eval_set}.json"))["tasks"]
    return [json.dumps([t["scene"], t["agentPose"], t["target_position"]], sort_keys=True) for t in tasks]


def identities(path):
    found = set()
    for spec in yaml.safe_load(open(path))["envs"]:
        config, (low, high) = spec["config"], spec["seed"][:2]
        assert high - low + 1 >= spec["n_envs"] or len(spec["seed"]) == 2 or spec["seed"][2] > 1, path
        seeds = range(low, high + 1)
        if "eval_set" in config:
            tasks = navigation_tasks(config["eval_set"])
            found |= {tasks[s % len(tasks)] for s in seeds}
        else:
            found |= {(spec["name"], config.get("env_id"), s) for s in seeds}
    return found


@pytest.mark.parametrize("train,val", PAIRS, ids=lambda p: os.path.basename(p))
def test_train_and_val_share_no_task(train, val):
    assert not identities(train) & identities(val)


@pytest.mark.parametrize("env", ["frozenlake", "navigation", "primitive_skill", "sokoban"])
def test_eval_shares_no_task_with_train(env):
    evaluated = identities(os.path.join(ROOT, f"examples/evaluate/{env}/config.yaml"))
    for train, _ in PAIRS:
        if os.path.basename(os.path.dirname(train)) == env:
            assert not identities(train) & evaluated, train


def room(seed):
    from vagen.envs.sokoban.patch_sokoban_env import PatchedSokobanEnv

    env = PatchedSokobanEnv(dim_room=(6, 6), max_steps=100, num_boxes=1)
    env.reset(seed=seed, min_solution_steps=[1, 5])
    return env.room_fixed.tobytes() + env.room_state.tobytes()


def test_sokoban_seed_gives_one_room_in_every_process():
    code = ("import hashlib, contextlib, os\nfrom tests.test_train_val_split import room\n"
            "with contextlib.redirect_stdout(open(os.devnull, 'w')):\n    r = [room(s) for s in range(40)]\n"
            "print(hashlib.md5(b''.join(r)).hexdigest())")
    out = [subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": ROOT, "PYTHONHASHSEED": h}).stdout.split()[-1] for h in "12"]
    assert out[0] == out[1]
