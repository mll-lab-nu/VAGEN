"""Invariants across every shipped example, checked from the files themselves.

Each of these corresponds to something that shipped broken and that the suite did not
notice, because nothing compared a script against the yaml it loads.
"""

from __future__ import annotations

import glob
import os
import re

import pytest
from omegaconf import OmegaConf

from launch_scripts import TRAIN_SCRIPTS, as_int, data_yamls, effective, launch

#: Anchored to the repo, not the working directory. Read at module scope from a relative
#: path, a pytest run from anywhere but the root failed at COLLECTION and took the whole
#: suite with it -- not just this file.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = TRAIN_SCRIPTS
assert SCRIPTS, "no training scripts found; the glob is wrong, not the repo empty"

#: Kept out of the "every yaml is reachable" check, with the reason.
UNREFERENCED_BY_DESIGN = {
    # A frozen copy of the pre-2026-08-10 environment for reproducing the `*_old` wandb
    # runs: it differs from the live yaml by exactly `strict_format: false` and
    # `format_reward: 0.1`, and the rationale for both is in
    # vagen/envs/sokoban/sokoban_env.py's `strict_format` comment. Unrunnable without
    # hand-editing a script, which is the hazard this test exists to catch -- exempted
    # deliberately, because reproducing an old run is what it is for.
    "examples/train/sokoban/train_sokoban_vision_oldenv.yaml",
}


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_concat_episode_fits_the_response_region(script):
    """★ T*g <= max_response_length. spatial_gym shipped six scripts where it did not:
    11 turns of 1024 against a 2000-token region, so `exhausted()` ended every episode
    around turn 3 of 11 -- and that env pays its reward only on turn 11, so the runs could
    not score at all while every other metric looked ordinary."""
    if effective(script)["trainer.harness"] != "concat":
        pytest.skip("only concat holds the whole episode in one row")
    n_r = as_int(script, "data.max_response_length")
    for path in data_yamls(script):
        for spec in OmegaConf.to_container(OmegaConf.load(path)).get("envs", []):
            g = spec.get("response_length_per_turn")
            if not g:
                continue
            need = int(spec.get("max_turns", 1)) * int(g)
            assert need <= n_r, (
                f"{os.path.basename(script)} + {os.path.basename(path)}: "
                f"{spec.get('max_turns')} turns x {g} = {need} > max_response_length {n_r}")


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_context_window_covers_both_regions(script):
    ctx = as_int(script, "actor_rollout_ref.rollout.max_model_len")
    if ctx is None:
        pytest.skip("inherits the engine default")
    n_p = as_int(script, "data.max_prompt_length")
    n_r = as_int(script, "data.max_response_length")
    assert n_p + n_r <= ctx, f"{script}: prompt {n_p} + response {n_r} > max_model_len {ctx}"


@pytest.mark.parametrize(
    "name,min_prompt,compact_budget,summary_budget",
    [
        ("train_default_gae_qwen35_4b.sh", 2000, 2000, 300),
        ("train_default_gae_qwen3vl4b.sh", 1400, 1400, 300),
        ("train_default_gae_internvl35_2b.sh", 1600, 2000, 300),
        ("train_default_gae_glm46v_flash.sh", 1400, 1400, 128),
    ],
)
def test_new_vlm_compact_configs_match_measured_prompt_sizes(
    name, min_prompt, compact_budget, summary_budget
):
    """The shared 1000-token prompt region predates these processors.

    Measured Sokoban openings are 938 tokens for InternVL and 686 for GLM. Reopening
    from the old 300-token summary takes them to 1244 and 992 respectively, so inheriting
    the shared prompt size either crashes at the first compaction or leaves no useful
    margin. GLM needs 1400 so a long first response does not immediately close every
    conversation, while longer five-turn episodes still cross the trigger. Pin the
    family-specific numbers that were tested instead.
    """
    script = os.path.join(_ROOT, "examples/train/sokoban", name)
    text = open(script).read()
    assert as_int(script, "data.max_prompt_length") >= min_prompt
    assert as_int(script, "trainer.compact_budget") == compact_budget
    assert as_int(script, "trainer.compact_summary_budget") == summary_budget
    if "internvl" in name:
        assert "actor_rollout_ref.model.use_fused_kernels=False" in text
        assert "actor_rollout_ref.rollout.enable_chunked_prefill=False" in text
        assert (
            "+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides."
            "tie_word_embeddings=false"
        ) in text
        assert "actor_rollout_ref.rollout.val_kwargs.do_sample=True" in text
        assert "reasoning_config.reasoning_start_str" in text
        assert "reasoning_config.reasoning_end_str" in text
        assert "engine_kwargs.sglang.reasoning_parser=qwen3" in text
        assert "engine_kwargs.sglang.enable_strict_thinking=True" in text
        assert "~data.apply_chat_template_kwargs.enable_thinking" in text
        for yaml_path in data_yamls(script):
            for spec in OmegaConf.load(yaml_path).envs:
                assert spec.config.prompt_format == "free_think"
                assert spec.config.strict_format is True
                assert spec.thinking_token_budget == 512
                assert list(spec.stop_strings) == ["</answer>"]
    if "glm46v" in name:
        assert "data.apply_chat_template_kwargs.enable_thinking=True" in text
        # Sampling may still use top-k/top-p/repetition penalty, but PPO must compare
        # actor logprobs against the model's raw distribution rather than vLLM's
        # processed sampling distribution.
        assert "actor_rollout_ref.rollout.logprobs_mode=raw_logprobs" in text
        for yaml_path in data_yamls(script):
            for spec in OmegaConf.load(yaml_path).envs:
                assert spec.config.prompt_format == "free_think"
                # Native boxed actions keep rollouts moving while the shared tagged
                # protocol is learned; they remain format-incorrect and earn no bonus.
                assert spec.config.strict_format is False
                assert list(spec.stop_strings) == ["</answer>", "<|end_of_box|>"]

    for yaml_path in data_yamls(script):
        for spec in OmegaConf.load(yaml_path).envs:
            assert int(spec.max_env_response_per_turn) >= 320, (
                f"{yaml_path}: InternVL continuations measure 278-292 tokens; a lower "
                "cap clips the observation before the next model call"
            )


def test_qwen35_thinking_configures_both_rollout_backends():
    script = os.path.join(
        _ROOT, "examples/train/sokoban/train_default_gae_qwen35_4b_think.sh"
    )
    text = open(script).read()
    assert "engine_kwargs.vllm.reasoning_config.reasoning_start_str" in text
    assert "engine_kwargs.sglang.reasoning_parser=qwen3" in text
    assert "engine_kwargs.sglang.enable_strict_thinking=True" in text


def test_every_example_yaml_is_reachable_from_a_script():
    """★ Seven sokoban yamls were orphans, including the only pair configured for the
    thinking arm -- and they pointed the reader at a training script for a flag that
    existed in no file. A config nobody can run is a config nobody maintains."""
    referenced = set()
    for script in SCRIPTS:
        referenced.update(os.path.normpath(p) for p in data_yamls(script))
    exempt = {os.path.normpath(os.path.join(_ROOT, p)) for p in UNREFERENCED_BY_DESIGN}
    orphans = sorted(
        p for p in glob.glob(os.path.join(_ROOT, "examples/train/*/*.yaml"))
        if os.path.normpath(p) not in referenced and os.path.normpath(p) not in exempt
        and os.path.basename(p) != "seeds.yaml"  # seed lists that data yamls reference
    )
    assert not orphans, f"no .sh loads these: {orphans}"


def test_experiment_name_defaults_are_unique():
    """★ 15 scripts across five directories shared a default with a sibling, so
    the experiment directory collided: running two arms back to back overwrote the first
    one's checkpoints, and both reported under one wandb name."""
    seen = {}
    for script in SCRIPTS:
        seen.setdefault(launch(script)[0]["trainer.experiment_name"], []).append(script)
    clashes = {k: v for k, v in seen.items() if len(v) > 1}
    assert not clashes, f"shared EXPERIMENT_NAME defaults: {clashes}"


def test_the_two_seed_derivations_agree():
    """★ Evaluation hashed `split` into the per-spec RNG seed and training did not, so the
    same directive produced different seeds on the two sides -- which makes "evaluate on
    the val seeds" unreachable through the directive, and weakens any check that compares
    declared ranges rather than realised sets."""
    from types import SimpleNamespace

    from vagen.evaluation.seeding import generate_seeds_for_spec as ev
    from vagen.training.dataset import _generate_seeds_for_spec as tr

    for directive in ([100, 200], [1, 50, 1], [7]):
        a = SimpleNamespace(name="Sokoban", n_envs=8, seed=directive, seed_list=None, split="test")
        b = SimpleNamespace(name="Sokoban", n_envs=8, seed=directive, seed_list=None)
        assert ev(a, 0, 0) == tr(b, 0, 0), f"diverged on seed: {directive}"


def test_a_seed_list_of_exactly_n_envs_is_accepted_on_both_sides():
    """Training demanded *more* than n_envs and then sliced to n_envs, so naming exactly
    the seeds you want was rejected. Evaluation always accepted it."""
    from types import SimpleNamespace

    from vagen.evaluation.seeding import generate_seeds_for_spec as ev
    from vagen.training.dataset import _generate_seeds_for_spec as tr

    a = SimpleNamespace(name="S", n_envs=3, seed=[0], seed_list=[1, 2, 3], split="test")
    b = SimpleNamespace(name="S", n_envs=3, seed=[0], seed_list=[1, 2, 3])
    assert ev(a, 0, 0) == [1, 2, 3]
    assert tr(b, 0, 0) == [1, 2, 3]


@pytest.mark.parametrize("script", SCRIPTS)
def test_the_run_is_stopped_by_its_step_count_and_not_by_an_epoch_count(script):
    """★ verl's fit loop is `for epoch in range(trainer.total_epochs)`, and
    total_training_steps only ends it early. So the real bound is

        min(total_training_steps, total_epochs * floor(n_envs / train_batch_size))

    and with verl's default total_epochs=30 the right-hand term binds whenever the seed
    list is small. spatial_gym (n_envs 50, train_batch_size 32, drop_last=True) got one
    step an epoch and stopped at 30 of its 401 -- never reaching save_freq=100, so a run
    that looked configured for 401 steps produced 30 and no checkpoint. navigation
    stopped at 270. Nothing said so: the run simply ended and reported success.
    """
    shared = OmegaConf.load(os.path.join(_ROOT, "vagen/configs/vagen_multiturn.yaml")).trainer
    # ★ Fall back to the shared default rather than skipping. Skipping here is what let the
    # inverse bug through: with total_epochs raised to 100000 to stop epochs binding, a
    # script that omitted the step count would have verl derive
    # `len(dataloader) * total_epochs` -- millions of steps, an LR warmup that never
    # completes, and no stop condition. The default has to be exercised, not stepped over.
    steps = as_int(script, "trainer.total_training_steps")
    if steps is None:
        steps = shared.total_training_steps
        assert steps is not None, (
            "neither the script nor vagen_multiturn.yaml pins trainer.total_training_steps, "
            "so verl derives it as len(dataloader) * total_epochs -- an unbounded run")
    batch = as_int(script, "data.train_batch_size")
    if batch is None:
        pytest.skip("script does not pin a batch size")

    yamls = data_yamls(script)
    train_yaml = next((y for y in yamls if "/train_" in y), None)
    if train_yaml is None:
        pytest.skip("script names no train yaml")
    cfg = OmegaConf.load(train_yaml)
    n_envs = sum(int(e["n_envs"]) for e in cfg["envs"])

    # `is None`, not `or`: a script setting total_epochs=0 would otherwise fall through to
    # the shared default and pass while doing zero steps.
    epochs = as_int(script, "trainer.total_epochs")
    if epochs is None:
        epochs = int(shared.total_epochs)

    per_epoch = n_envs // batch          # drop_last=True
    assert per_epoch >= 1, (
        f"train_batch_size={batch} exceeds n_envs={n_envs}, so drop_last discards every "
        f"batch and the run does zero steps")
    assert epochs * per_epoch >= steps, (
        f"{os.path.basename(script)} asks for {steps} steps but can only reach "
        f"{epochs * per_epoch} ({per_epoch} steps/epoch x {epochs} epochs): "
        f"n_envs={n_envs}, train_batch_size={batch}")


def test_the_shared_config_bounds_a_run_that_names_no_step_count():
    """★ The two keys are a pair, and raising one without pinning the other is a trap.

    total_epochs is 100000 so that an epoch count can never stop a run before its steps do
    (see the test above). But verl computes

        total_training_steps = len(train_dataloader) * total_epochs        [ray_trainer.py]

    whenever total_training_steps is null, and hands the result to the LR scheduler as its
    horizon. Left null, a launch that did not pass the flag would compute millions of steps:
    the warmup ramp never completes, the cosine decay is flat, and nothing ever stops it.

    Every shipped script passes the flag, so the parametrized test above never reaches the
    default -- which is exactly why this one has to check it directly.
    """
    trainer = OmegaConf.load(
        os.path.join(_ROOT, "vagen/configs/vagen_multiturn.yaml")).trainer
    epochs = trainer.get("total_epochs")
    steps = trainer.get("total_training_steps")
    assert epochs is not None and int(epochs) > 0, "total_epochs must be set"
    assert steps is not None and int(steps) > 0, (
        f"vagen_multiturn.yaml sets total_epochs={epochs} but leaves total_training_steps "
        f"null, so verl derives it as len(dataloader) * {epochs} -- an unbounded run with "
        f"a broken LR schedule for anyone who does not pass the flag")


def test_a_seed_list_can_name_a_shared_seeds_file():
    """`seed_list: seeds.yaml:test` reads list `test` from a yaml beside the data yaml."""
    from vagen.training.dataset import load_envspecs

    shared = OmegaConf.load(os.path.join(_ROOT, "examples/train/sokoban/seeds.yaml")).test
    for name in ("test_sokoban_vision.yaml", "test_sokoban_vision_sr.yaml"):
        spec = load_envspecs(os.path.join(_ROOT, "examples/train/sokoban", name)).specs[0]
        assert spec.seed_list == list(shared) and len(spec.seed_list) == spec.n_envs == 256


def test_env_overrides_merge_into_every_spec_config():
    """`+data.env_overrides.<key>=v` reaches the env config of train and val specs alike."""
    from vagen.training.dataset import apply_env_overrides, load_envspecs

    specs = load_envspecs(os.path.join(_ROOT, "examples/train/sokoban/test_sokoban_vision_sr.yaml")).specs
    apply_env_overrides(specs, OmegaConf.from_dotlist(
        ["state_reward.scorer=exact", "state_reward.state_estimation.reward=0.10"]))
    sr = specs[0].config["state_reward"]
    assert sr["scorer"] == "exact" and sr["state_estimation"] == {"enable": True, "reward": 0.10}
    assert sr["score_base"] == 0.334  # untouched keys survive the merge


def test_train_env_overrides_reach_the_training_data_only(tmp_path):
    """Training-only shaping must not change what validation measures."""
    from vagen.training.dataset import AgenticDataset

    soko = os.path.join(_ROOT, "examples/train/sokoban")
    train, test = os.path.join(soko, "train_sokoban_vision_sr.yaml"), os.path.join(soko, "test_sokoban_vision_sr.yaml")
    config = OmegaConf.create({
        "train_files": train, "val_files": [test],
        "env_overrides": {"state_reward": {"scorer": "exact"}},
        "train_env_overrides": {"state_reward": {"prediction_scoring": "change"}},
    })
    def sr(files):
        return AgenticDataset(files, config).items[0]["config"]["state_reward"]

    assert sr(train)["scorer"] == "exact" and sr(train)["prediction_scoring"] == "change"
    assert sr([test])["scorer"] == "exact" and "prediction_scoring" not in sr([test])


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_every_script_composes_with_hydra(script):
    """★ `+key=v` fails at startup once vagen_multiturn.yaml declares `key`, after the GPUs
    are allocated. Compose each script's real arguments the way vagen.training.main does."""
    import importlib.util

    if importlib.util.find_spec("verl") is None:
        pytest.skip("verl is not installed; its trainer configs are needed to compose")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from launch_scripts import run_script

    rc, argv, _, err = run_script(script)
    assert rc == 0, err
    GlobalHydra.instance().clear()
    with initialize_config_dir(os.path.join(_ROOT, "vagen/configs"), version_base=None):
        cfg = compose("vagen_multiturn", overrides=argv[2:])
    assert cfg.trainer.experiment_name and cfg.actor_rollout_ref.model.path
