"""FrozenLake state reward: exact scorer on hand-made maps, and opt-in only."""
from __future__ import annotations

import asyncio
import glob

import pytest
import yaml

from vagen.envs import build_env
from vagen.envs._common.rewards import StateRewardWrapper
from vagen.envs.frozenlake.frozenlake_env import FrozenLake
from vagen.envs.frozenlake.state_reward_spec import exact_relations, relations

# P at (1,1), goal at (3,2), holes at (0,3) and (1,0).
MAP = ["FFFH", "HSFF", "FFFF", "FFGF"]
SR = {
    "state_estimation": {"enable": True, "reward": 0.1},
    "transition_prediction": {"enable": True, "reward": 0.1},
    "scorer": "exact",
    "score_base": 0.0,
}


def _env(state_reward=None, prompt_format="wm"):
    cfg = {"desc": MAP, "render_mode": "text", "prompt_format": prompt_format}
    if state_reward is not None:
        cfg["state_reward"] = state_reward
    env = build_env(FrozenLake, cfg, max_turns=5)
    asyncio.run(env.reset(seed=0))
    return env


def _inner(env):
    while not isinstance(env, FrozenLake):
        env = env.env
    return env


def wm(perception, prediction, answer):
    return (f"<perception>{perception}</perception><reasoning>r</reasoning>"
            f"<prediction>{prediction}</prediction><answer>{answer}</answer>")


def _rel(obj, v, h):
    return {"object_id": obj, "vertical_relation": v, "horizontal_relation": h}


def test_relations_are_relative_to_the_player():
    env = _env()
    assert relations(_inner(env)) == [
        _rel("goal", "below", "right"),
        _rel("hole", "above", "right"),
        _rel("hole", "same", "left"),
    ]
    asyncio.run(env.step(wm("x", "y", "Down")))
    assert relations(_inner(env)) == [
        _rel("goal", "below", "right"),
        _rel("hole", "above", "right"),
        _rel("hole", "above", "left"),
    ]


def test_exact_parser_reads_the_prompt_vocabulary():
    text = ("The goal is below and right of the player, and there is a hole above and "
            "same column of the player, and the hole is same row and left of the player")
    assert exact_relations(text) == [
        _rel("goal", "below", "right"),
        _rel("hole", "above", "same"),
        _rel("hole", "same", "left"),
    ]
    # Ambiguous or unstated axes stay missing; non-objects are ignored.
    assert exact_relations("The goal is above and below") == [_rel("goal", None, None)]
    assert exact_relations("the whole lake is frozen") == []


PERCEPTION = ("The goal is below and right of the player, and there is a hole above and right "
              "of the player, and there is a hole same row and left of the player")
AFTER_DOWN = ("The goal will be below and right of the player, and the hole will be above and "
              "right of the player, and the hole will be above and left of the player")


def test_exact_description_earns_full_reward():
    env = _env(SR)
    _, _, _, info = asyncio.run(env.step(wm(PERCEPTION, AFTER_DOWN, "Down")))
    assert info["state_reward/state_estimation"] == pytest.approx(0.1)
    assert info["state_reward/transition_prediction"] == pytest.approx(0.1)


def test_wrong_description_earns_less():
    env = _env(SR)
    wrong = "The goal is above and left of the player"
    _, _, _, info = asyncio.run(env.step(wm(wrong, wrong, "Down")))
    assert info["state_reward/state_estimation"] < 0.05
    assert info["state_reward/transition_prediction"] < 0.05


def test_change_scoring_pays_only_for_what_moved():
    # Right only moves the goal into the player's column.
    after_right = ("The goal will be below and same column of the player, and the hole will be "
                   "above and right of the player, and the hole will be same row and left of the player")
    env = _env({**SR, "prediction_scoring": "change"})
    copy = PERCEPTION.replace(" is ", " will be ")
    _, _, _, info = asyncio.run(env.step(wm(PERCEPTION, copy, "Right")))
    assert info["state_reward/transition_prediction"] == 0.0
    env = _env({**SR, "prediction_scoring": "change"})
    _, _, _, info = asyncio.run(env.step(wm(PERCEPTION, after_right, "Right")))
    assert info["state_reward/transition_prediction"] == pytest.approx(0.1)


def test_state_reward_needs_the_wm_format():
    with pytest.raises(ValueError):
        _env(SR, prompt_format="free_think")


@pytest.mark.parametrize(
    "path",
    sorted(p for p in glob.glob("examples/train/frozenlake/*.yaml") if not p.endswith("_sr.yaml")),
)
def test_existing_configs_are_not_wrapped(path):
    cfg = dict(yaml.safe_load(open(path))["envs"][0]["config"])
    assert "state_reward" not in cfg
    env = build_env(FrozenLake, cfg, max_turns=5)
    assert not isinstance(env.env, StateRewardWrapper)


@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_sr_yamls_only_add_the_format_and_state_reward(split):
    d = "examples/train/frozenlake"
    base = yaml.safe_load(open(f"{d}/{split}_frozenlake_vision.yaml"))["envs"][0]
    sr = yaml.safe_load(open(f"{d}/{split}_frozenlake_vision_sr.yaml"))["envs"][0]
    cfg = dict(sr["config"])
    assert cfg.pop("prompt_format") == "wm"
    assert cfg.pop("state_reward")["transition_prediction"]["enable"] is True
    assert {**sr, "config": cfg} == base


def test_system_prompt_rule_follows_is_slippery():
    from vagen.envs.frozenlake.utils.prompt import system_prompt
    assert "slippery" not in system_prompt(False)
    assert "one tile in the chosen direction" in system_prompt(False)
    assert "Frozen tiles are slippery" in system_prompt(True)
