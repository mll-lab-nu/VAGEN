"""Every launch script under examples/train must name things that exist.

These are the entry points a new user copies, and nothing else checks them: a renamed
estimator, a required hyperparameter left unset, or a state reward switched on for an
environment that has no spec all fail only once a cluster is up and a rollout has run.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess

import pytest
import yaml

import vagen.algorithms  # noqa: F401  registers the estimators
from launch_scripts import TRAIN_SCRIPTS, data_yamls, effective, launch, shared_defaults
from vagen.algorithms import TRAJECTORY_ESTIMATORS

ALL_SHELL_SCRIPTS = sorted(
    glob.glob("examples/train/**/*.sh", recursive=True)
    + glob.glob("examples/evaluate/**/*.sh", recursive=True)
)
VERL_OWN = {"gae", "grpo", "reinforce_plus_plus", "rloo", "remax"}


def test_there_are_scripts_to_check():
    assert TRAIN_SCRIPTS, "found no example scripts; this test is silently vacuous"


def test_sglang_is_the_default_rollout_engine():
    defaults = shared_defaults()
    installer = open("scripts/install.sh").read()
    assert defaults["actor_rollout_ref.rollout.name"] == "sglang"
    assert defaults["actor_rollout_ref.rollout.free_cache_engine"] == "False"
    assert defaults["trainer.use_v1"] == "False"
    assert defaults["trainer.v1.trainer_mode"] == "colocate_async"
    assert defaults["transfer_queue.enable"] == "False"
    assert 'export BACKEND=${BACKEND:-sglang}' in installer
    for path in TRAIN_SCRIPTS:
        assert "actor_rollout_ref.rollout.free_cache_engine" not in launch(path)[0], path


@pytest.mark.parametrize(
    "environment,launcher",
    [
        ("frozenlake", "eval_qwen25_vl_3b.sh"),
        ("navigation", "eval_qwen25_vl_7b.sh"),
        ("primitive_skill", "eval_qwen25_vl_3b.sh"),
        ("sokoban", "eval_qwen25_vl_3b.sh"),
        ("spatial_gym", "eval_qwen25_vl_3b.sh"),
    ],
)
def test_each_environment_has_both_local_engine_launchers(environment, launcher):
    for backend in ("sglang", "vllm"):
        assert os.path.isfile(f"examples/evaluate/{environment}/{backend}/{launcher}")


def test_sglang_eval_launchers_are_seeded_and_deterministic():
    launchers = glob.glob("examples/evaluate/*/sglang/eval_*.sh")
    assert len(launchers) == 5
    for path in launchers:
        assert "serve_sglang" in open(path).read(), path
    serve = open("examples/evaluate/serve.sh").read()
    sglang = serve.split("serve_sglang() {", 1)[1].split("\n}", 1)[0]
    assert "--random-seed" in sglang and "--enable-deterministic-inference" in sglang


@pytest.mark.parametrize("path", ALL_SHELL_SCRIPTS)
def test_every_example_shell_script_parses(path):
    subprocess.run(["bash", "-n", path], check=True)


@pytest.mark.parametrize("path", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_training_examples_use_canonical_entrypoints(path):
    launch(path)  # asserts the script runs `python3 -m vagen.training.main`
    assert effective(path)["data.custom_cls.path"] == "pkg://vagen.training.dataset"


def test_examples_do_not_reference_removed_packages():
    legacy = re.compile(
        r"vagen(?:\.|/)(?:core|agent_loop|trainer|custom_advantage|custom_filter|"
        r"custom_metric|custom_loss|evaluate|envs_remote|main_ppo|gym_agent_dataset|rewards)"
    )
    offenders = []
    shipped = glob.glob("examples/train/**/*", recursive=True)
    shipped += glob.glob("examples/evaluate/**/*", recursive=True)
    for path in shipped:
        if not os.path.isfile(path):
            continue
        try:
            text = open(path).read()
        except UnicodeDecodeError:
            continue
        if legacy.search(text):
            offenders.append(path)
    assert not offenders, f"examples reference removed package paths: {offenders}"


@pytest.mark.parametrize("path", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_the_estimator_exists(path):
    """A renamed estimator turns every script that used it into a startup failure."""
    est = effective(path)["algorithm.adv_estimator"]
    assert est in TRAJECTORY_ESTIMATORS or est in VERL_OWN, (
        f"{path} selects adv_estimator={est!r}, which is neither registered by VAGEN "
        f"{sorted(TRAJECTORY_ESTIMATORS)} nor one of verl's own"
    )


@pytest.mark.parametrize("path", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_state_reward_is_only_switched_on_where_a_spec_exists(path):
    """Every dataset that enables state reward must name a capable environment."""
    import vagen.envs.registry as R
    from vagen.envs._common.rewards import state_reward_spec_of

    STATE_REWARD_SPECS = {}
    for n in R.list_envs():
        try:
            c = R.get_env_cls(n)
        except ImportError:  # optional env dependencies (mani_skill, matplotlib, ...)
            continue
        if state_reward_spec_of(c):
            STATE_REWARD_SPECS[n] = c

    for yaml_path in data_yamls(path):
        if not os.path.exists(yaml_path):
            continue
        for spec in (yaml.safe_load(open(yaml_path)) or {}).get("envs", []):
            settings = (spec.get("config") or {}).get("state_reward") or {}
            enabled = any((settings.get(n) or {}).get("enable", False)
                          for n in ("state_estimation", "transition_prediction"))
            if enabled:
                assert spec["name"] in STATE_REWARD_SPECS, (
                    f"{yaml_path} enables state reward for {spec['name']!r}, which declares "
                    f"no STATE_REWARD_SPEC; capable envs: {sorted(STATE_REWARD_SPECS)}"
                )


@pytest.mark.parametrize("path", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_the_yaml_it_points_at_exists(path):
    """A script referring to a data yaml that was renamed fails at load, not at parse."""
    yamls = data_yamls(path)
    assert yamls, f"{path} names no data yaml"
    for y in yamls:
        assert os.path.exists(y), f"{path}: {y} does not exist"


# --------------------------------------------- an environment declares its own capability


def test_the_capability_lives_on_the_environment_not_in_a_table():
    """★ The point of moving the spec next to the environment.

    `STATE_REWARD_SPECS = {"Sokoban": ...}` in the agent loop meant the loop had to be
    edited whenever an environment gained the capability, the environment could not be
    read to find out whether it had it, and a name spelled one way in the registry and
    another in the table failed only once a run was up. Sokoban now declares
    `STATE_REWARD_SPEC` and the shared environment factory asks the class.
    """
    import inspect

    from vagen.envs.sokoban.sokoban_env import Sokoban
    import vagen.envs._common.rewards.factory as state_reward
    from vagen.envs._common.rewards import state_reward_spec_of, supports_state_reward

    assert supports_state_reward(Sokoban), "Sokoban no longer declares its spec"
    assert state_reward_spec_of(Sokoban).object_weights, "the declared spec is empty"

    assert not hasattr(state_reward, "STATE_REWARD_SPECS"), (
        "the central table is back; an environment's capability belongs on the environment"
    )
    src = inspect.getsource(state_reward._with_state_reward)
    assert "state_reward_spec_of" in src, "the factory no longer asks the environment class"


def test_env_specific_reward_code_is_not_in_the_generic_package():
    """The env axis owns shared reward machinery; implementations own their specs.

    That the old `vagen/rewards` package stays gone is test_repository_structure.py's job.
    """
    generic_dir = "vagen/envs/_common/rewards"
    generic = set(os.listdir(generic_dir))
    for env_name in ("sokoban", "frozenlake", "navigation", "primitive_skill", "spatial_gym"):
        assert f"{env_name}.py" not in generic, (
            f"{generic_dir}/{env_name}.py is environment-specific; move it under "
            f"vagen/envs/{env_name}/"
        )
    assert os.path.exists("vagen/envs/sokoban/state_reward_spec.py")


def test_the_state_reward_example_owns_the_judge_lifecycle():
    path = "examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh"
    assert "scripts/start_judge.sh" in open(path).read()
    helper = open("scripts/start_judge.sh").read()
    assert "scripts/launch_judge.sh" in helper and "/health" in helper and "trap " in helper
    assert data_yamls(path) == [os.path.abspath(f"examples/train/sokoban/{n}_sokoban_vision_sr.yaml")
                                for n in ("train", "test", "dev")]
    state_reward = yaml.safe_load(open("examples/train/sokoban/train_sokoban_vision_sr.yaml"))["envs"][0]["config"]["state_reward"]
    assert state_reward["scorer"] == "judge"
    assert state_reward["judge_base_url"] == "http://127.0.0.1:8123/v1"


#: The validated bi-level state-reward recipe, shared by sokoban and frozenlake.
BI_LEVEL_RECIPE = {
    "algorithm.adv_estimator": "bi_level_gae",
    "critic.enable": "True",
    "algorithm.gamma_turn": "0.7",
    "algorithm.lambda_turn": "0.95",
    "algorithm.lambda_token": "1.0",
    "algorithm.bi_level_mix": "0.75",
    "actor_rollout_ref.actor.clip_ratio_high": "0.28",
    "trainer.best_actor_metric": "traj_success",
    "trainer.project_name": "vagen-experiments",
    "seed": "1",
}
BI_LEVEL_ENV_OVERRIDES = {
    "data.env_overrides.state_reward.scorer": "exact",
    "data.env_overrides.state_reward.score_base": "0.432",
    "data.env_overrides.state_reward.aggregation": "episode_mean",
    "data.train_env_overrides.state_reward.prediction_scoring": "change",  # training-only
    "data.env_overrides.state_reward.state_estimation.reward": "0.10",
    "data.env_overrides.state_reward.transition_prediction.reward": "0.10",
}


@pytest.mark.parametrize("env", ["sokoban", "frozenlake"])
def test_bi_level_state_reward_scripts_use_the_validated_recipe(env):
    path = f"examples/train/{env}/train_bi_level_gae_sr_qwen25vl3b.sh"
    cfg = effective(path)
    for key, value in {**BI_LEVEL_RECIPE, **BI_LEVEL_ENV_OVERRIDES}.items():
        assert cfg[key] == value, key
    assert cfg.get("data.env_overrides.prompt_examples") == ("balanced" if env == "sokoban" else None)
    # the exact scorer needs no judge, so the script does not start one
    code = [l for l in open(path) if not l.lstrip().startswith("#")]
    assert not any("start_judge.sh" in l for l in code)
    assert data_yamls(path) == [os.path.abspath(f"examples/train/{env}/{n}_{env}_vision_sr.yaml")
                                for n in ("train", "test", "dev")]


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_the_judge_launcher_is_seeded_and_sglang_is_deterministic(backend, tmp_path):
    """Run scripts/launch_judge.sh with python stubbed and read the server command it execs."""
    for rel, body in (("env/bin/python", '#!/bin/sh\nfor a in "$@"; do printf "ARG %s\\n" "$a"; done\n'),
                      ("cuda/bin/nvcc", "#!/bin/sh\n")):
        stub = tmp_path / rel
        stub.parent.mkdir(parents=True, exist_ok=True)
        stub.write_text(body)
        stub.chmod(0o755)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "ENV": str(tmp_path / "env"),
           "CUDA_HOME": str(tmp_path / "cuda"), "CUDA_VISIBLE_DEVICES": "0",
           "BACKEND": backend, "SEED": "7"}
    p = subprocess.run(["bash", "scripts/launch_judge.sh"], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    argv = [ln[4:] for ln in p.stdout.splitlines() if ln.startswith("ARG ")]
    seed_flag = "--random-seed" if backend == "sglang" else "--seed"
    assert argv[argv.index(seed_flag) + 1] == "7", argv
    assert ("--enable-deterministic-inference" in argv) == (backend == "sglang"), argv


# ------------------------------------------- a seed that indexes data, not a generator


#: Envs whose seed selects a fixed on-disk sample rather than seeding a generator, with
#: the directory each seed resolves to. frozenlake and sokoban generate their layouts, so
#: any seed is valid for them and none of this applies.
DATASET_BACKED = {"SpatialGym": lambda seed: f"run{seed:02d}"}

DATA_YAMLS = sorted(glob.glob("examples/train/*/*.yaml"))


def _dataset_specs(path):
    for spec in (yaml.safe_load(open(path)) or {}).get("envs", []) or []:
        if spec.get("name") in DATASET_BACKED:
            yield spec


@pytest.mark.parametrize("path", DATA_YAMLS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_every_seed_a_config_asks_for_resolves_to_data_that_exists(path):
    """★ For a dataset-backed env the seed is an array index, so a range wider than the
    dataset is a crash rather than more variety.

    test_spatial_gym_vision.yaml asked for [1000,1049] to be disjoint from train, and the
    training half asked for [0,49] against a 20-room download. ImageHandler.load_data
    asserts the directory exists, so both failed -- but only once a rollout had started,
    on a box that took minutes to reach that point.
    """
    for spec in _dataset_specs(path):
        data_dir = spec["config"]["data_dir"]
        if not os.path.isdir(data_dir):
            pytest.skip(f"{data_dir} not downloaded; see the env README")
        lo, hi, limit = spec["seed"]
        naming = DATASET_BACKED[spec["name"]]
        # Check the whole declared range, not a sample of it: the sampler is random, so
        # sampling would make this test flaky in exactly the case it is meant to catch.
        missing = [s for s in range(lo, hi + 1) if not os.path.isdir(os.path.join(data_dir, naming(s)))]
        assert not missing, (
            f"{path}: seed range [{lo},{hi}] includes {missing[:5]} which have no data "
            f"under {data_dir}"
        )
        assert (hi - lo + 1) * limit >= spec["n_envs"], (
            f"{path}: {hi - lo + 1} seeds used {limit}x cannot supply n_envs="
            f"{spec['n_envs']}; the dataset builder raises rather than sampling fewer"
        )


def test_train_and_val_do_not_share_a_dataset_sample():
    """★ Held-out means held out. These were identical ranges once, and validation was
    reporting training performance -- a number that looks like generalisation and is not.
    """
    import collections

    by_env = collections.defaultdict(dict)
    for path in DATA_YAMLS:
        kind = "train" if os.path.basename(path).startswith("train") else "val"
        for spec in _dataset_specs(path):
            lo, hi, _ = spec["seed"]
            by_env[(os.path.dirname(path), spec["name"])].setdefault(kind, set()).update(range(lo, hi + 1))

    checked = 0
    for (where, env), halves in by_env.items():
        if len(halves) < 2:
            continue
        checked += 1
        overlap = sorted(halves["train"] & halves["val"])
        assert not overlap, f"{where}: {env} trains and validates on samples {overlap[:5]}"
    assert checked, "no env had both a train and a val yaml; this test checked nothing"


@pytest.mark.parametrize("path", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_no_comment_hides_inside_a_line_continuation(path):
    """★ A `#` line after a trailing `\\` is not a comment -- it is arguments.

    These scripts are one long backslash-continued command, so a comment written between
    two flags is passed to hydra word by word. `bash -n` accepts it, the script is still
    executable, and the failure arrives as an unparseable override from a run that has
    already allocated GPUs. Caught while explaining why a flag had been turned off.
    """
    lines = open(path).read().splitlines()
    offenders = [
        (i + 1, ln.strip()[:60])
        for i, ln in enumerate(lines)
        if i and ln.lstrip().startswith("#") and lines[i - 1].rstrip().endswith("\\")
    ]
    assert not offenders, (
        f"{path}: these follow a line continuation, so they are arguments and not "
        f"comments: {offenders}"
    )


@pytest.mark.parametrize("script", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_one_seed_drives_every_component(script):
    """Every script sets only the top-level seed (default 1); each component reads ${seed}."""
    cfg = effective(script)
    assert cfg["seed"] == "1"
    seeds = {k: v for k, v in cfg.items() if k != "seed" and re.search(r"(^|[._])(random_)?seed$", k)}
    assert seeds and all(v == "${seed}" for v in seeds.values()), seeds


@pytest.mark.parametrize("script", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_global_knobs_reach_every_component(script):
    """`full_determinism=False` (required with trainer.use_v1) and the actor model path must
    reach every component, so no script pins a component's own copy."""
    cfg = effective(script)
    flags = {k: v for k, v in cfg.items() if k.endswith(".full_determinism")}
    assert flags and all(v == "${full_determinism}" for v in flags.values()), flags
    assert cfg["critic.model.path"] == "${actor_rollout_ref.model.path}"


@pytest.mark.parametrize("script", TRAIN_SCRIPTS, ids=lambda p: "/".join(p.split("/")[-2:]))
def test_scripts_turn_off_the_sglang_vlm_cache(script):
    """sglang's VLM cache serves stale image embeddings after a weight sync, so every
    script exports SGLANG_VLM_CACHE_SIZE_MB=0 for the training process."""
    _, environ = launch(script)
    assert environ.get("SGLANG_VLM_CACHE_SIZE_MB") == "0"
