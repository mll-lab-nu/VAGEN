"""Options used by the sokoban bi-level state-reward recipe: `balanced` prompt examples
and `change` prediction scoring."""
from __future__ import annotations

import asyncio
import re

import numpy as np
import pytest

from vagen.envs import build_env
from vagen.envs._common.rewards.spatial import change_f1, changed_relations
from vagen.envs.sokoban.sokoban_env import Sokoban
from vagen.envs.sokoban.state_reward_spec import exact_relations, relations
from vagen.envs.sokoban.utils.prompt import format_prompt
from vagen.envs.sokoban.utils.prompt_examples import BALANCED_EXAMPLES, PROMPT_EXAMPLES_ENV
from vagen.envs.sokoban.utils.utils import parse_response


# ----------------------------------------------------------------- prompt examples
def _prompt(seed=40002, **cfg):
    env = Sokoban(dict(render_mode="text", **cfg))
    asyncio.run(env.reset(seed))
    return asyncio.run(env.system_prompt())["obs_str"]


@pytest.mark.parametrize("fmt", ["wm", "wm_think", "free_think", "answer"])
@pytest.mark.parametrize("ex", [True, False])
def test_default_prompt_is_unchanged(monkeypatch, fmt, ex):
    monkeypatch.delenv(PROMPT_EXAMPLES_ENV, raising=False)
    cfg = dict(prompt_format=fmt, use_example_in_sys_prompt=ex)
    legacy = format_prompt(3, ",", add_example=ex, prompt_format=fmt)
    assert legacy in _prompt(**cfg)
    assert _prompt(**cfg) == _prompt(prompt_examples="current", **cfg)


def test_env_var_fallback_and_explicit_config_wins(monkeypatch):
    monkeypatch.delenv(PROMPT_EXAMPLES_ENV, raising=False)
    assert Sokoban(dict()).config.prompt_examples == "current"
    monkeypatch.setenv(PROMPT_EXAMPLES_ENV, "balanced")
    assert Sokoban(dict()).config.prompt_examples == "balanced"
    assert Sokoban(dict(prompt_examples="current")).config.prompt_examples == "current"
    with pytest.raises(ValueError):
        Sokoban(dict(prompt_examples="diagonal"))


def test_balanced_needs_a_structured_format():
    with pytest.raises(ValueError):
        _prompt(prompt_format="free_think", prompt_examples="balanced")


def _phrase(player, obj):
    dr, dc = int(np.sign(obj[0] - player[0])), int(np.sign(obj[1] - player[1]))
    return f"{ {-1: 'above', 0: 'same row', 1: 'below'}[dr]} and { {-1: 'left', 0: 'same column', 1: 'right'}[dc]}"


def test_balanced_examples_are_rule_consistent_and_box_on_axis():
    layouts = [((2, 1), (2, 2), (2, 4), ((2, 2), (2, 3))),
               ((3, 2), (2, 2), (1, 3), ((2, 2), (1, 2))),
               ((2, 4), (2, 3), (3, 2), ((2, 3), (2, 2)))]
    for (perc, _, pred, _), (pl, bx, tg, (p2, b2)) in zip(BALANCED_EXAMPLES, layouts):
        assert perc == f"The box is {_phrase(pl, bx)} of the player, and the target is {_phrase(pl, tg)} of the player"
        assert pred == f"The box will be {_phrase(p2, b2)} of the player, and the target will be {_phrase(p2, tg)} of the player"
        assert pl[0] == bx[0] or pl[1] == bx[1]
        for text in (perc, pred):
            assert {r["object_id"] for r in exact_relations(text)} == {"box", "target"}


@pytest.mark.parametrize("fmt", ["wm", "wm_think"])
def test_balanced_examples_pass_the_strict_format_check(fmt):
    p = _prompt(prompt_format=fmt, prompt_examples="balanced")
    blocks = re.findall(r"Example \d:\n(.*?</answer>)", p, re.S)
    assert [b.split("<perception>")[1].split("</perception>")[0] for b in blocks] == [e[0] for e in BALANCED_EXAMPLES]
    for b in blocks:
        parsed = parse_response(b.replace("\n", ""), action_sep=",", max_actions=3, prompt_format=fmt)
        assert parsed["format_correct"], b


# ----------------------------------------------------------------- change prediction scoring
W = {"target": 0.5, "box": 0.5}
VW = {"above": "above", "below": "below", "same": "in the same row"}
HW = {"left": "left", "right": "right", "same": "in the same column"}
BASE_CFG = dict(render_mode="text", strict_format=True, format_reward=0.03,
                min_solution_steps=[1, 5], map_partition="train", map_partition_modulus=4,
                map_partition_eval_bucket=0, max_actions_per_step=3)
SR_CFG = {"state_estimation": {"enable": True, "reward": 0.05},
          "transition_prediction": {"enable": True, "reward": 0.05},
          "score_base": 0.432, "credit_site": "section_end", "aggregation": "per_turn",
          "scorer": "exact", "prediction_scoring": "change"}


def sentence(items, verb="is"):
    parts = [f"the {i['object_id']} {verb} {VW[i['vertical_relation']]} and "
             f"{HW[i['horizontal_relation']]} of the player" for i in items]
    return (", and ".join(parts) + ".").capitalize()


def wm(perception, prediction, answer):
    return (f"<perception>{perception}</perception><reasoning>r</reasoning>"
            f"<prediction>{prediction}</prediction><answer>{answer}</answer>")


def _env(seed, state_reward=None):
    cfg = dict(BASE_CFG)
    if state_reward is not None:
        cfg["state_reward"] = state_reward
    env = build_env(Sokoban, cfg, max_turns=5)
    asyncio.run(env.reset(seed=seed))
    return env


def _inner(env):
    while not isinstance(env, Sokoban):
        env = env.env
    return env


def _opt_path(env):
    from vagen.envs.sokoban.patch_sokoban_env import get_shortest_action_path
    gym = _inner(env).env
    return [["Up", "Down", "Left", "Right"][a - 1]
            for a in get_shortest_action_path(gym.room_fixed, gym.room_state, 200)]


def _step(env, text):
    return asyncio.run(env.step(text))


def test_changed_relations_keep_only_changed_axes():
    before = [{"object_id": "box", "vertical_relation": "below", "horizontal_relation": "same"},
              {"object_id": "target", "vertical_relation": "below", "horizontal_relation": "right"}]
    after = [{"object_id": "box", "vertical_relation": "below", "horizontal_relation": "same"},
             {"object_id": "target", "vertical_relation": "same", "horizontal_relation": "right"}]
    assert changed_relations(before, after) == [
        {"object_id": "target", "axes": ("vertical_relation",), "vertical_relation": "same"}]
    assert change_f1(after, before, after, W) == 1.0
    assert change_f1(before, before, after, W) == 0.0
    assert change_f1(after, before, before, W) == 0.0


def test_prediction_copying_perception_earns_nothing():
    for seed in range(1, 40):
        env = _env(seed, SR_CFG)
        act = _opt_path(env)[0]
        before = relations(_inner(env))
        _, _, _, info = _step(env, wm(sentence(before), sentence(before, "will be"), act))
        assert info["state_reward/state_estimation"] == pytest.approx(0.05)
        assert info["state_reward/transition_prediction"] == 0.0, seed


def test_correct_post_action_prediction_earns_credit():
    paid = []
    for seed in range(1, 60):
        probe = _env(seed)
        act = ", ".join(_opt_path(probe)[:3])
        before = relations(_inner(probe))
        _step(probe, wm("x", "y", act))
        after = relations(_inner(probe))
        if not changed_relations(before, after):
            continue
        env = _env(seed, SR_CFG)
        _, _, _, info = _step(env, wm(sentence(before), sentence(after, "will be"), act))
        paid.append(info["state_reward/transition_prediction"])
    assert len(paid) > 10 and min(paid) > 0 and max(paid) == pytest.approx(0.05)


def test_wall_bump_turn_pays_no_prediction():
    for seed in range(1, 200):
        env = _env(seed, SR_CFG)
        gym = _inner(env).env
        r, c = gym.player_position
        for name, (dr, dc) in (("Up", (-1, 0)), ("Down", (1, 0)), ("Left", (0, -1)), ("Right", (0, 1))):
            if gym.room_fixed[r + dr, c + dc] == 0:
                before = relations(_inner(env))
                _, _, _, info = _step(env, wm(sentence(before), sentence(before, "will be"), name))
                assert info["state_reward/transition_prediction"] == 0.0
                return
    raise AssertionError("no wall found")


def test_state_scoring_is_the_default_and_unknown_modes_are_rejected():
    cfg = {k: v for k, v in SR_CFG.items() if k != "prediction_scoring"}
    for seed in range(1, 40):
        env = _env(seed, cfg)
        act = _opt_path(env)[0]
        before = relations(_inner(env))
        _, _, _, info = _step(env, wm(sentence(before), sentence(before, "will be"), act))
        if info["state_reward/transition_prediction"] > 0:
            break
    else:
        raise AssertionError("legacy scoring never paid a perception copy")
    with pytest.raises(ValueError):
        _env(1, {**SR_CFG, "prediction_scoring": "delta"})
