import os

from omegaconf import OmegaConf

from vagen.training.main import (
    _VAGEN_ROOT,
    _configure_backend_determinism,
    _fill_vagen_paths,
    _propagate_determinism_env,
)


def _config(*, rollout=False, reward_model=False, seed=42, backend="vllm"):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "full_determinism": rollout,
                    "seed": seed,
                    "name": backend,
                    "engine_kwargs": {},
                }
            },
            "reward": {
                "reward_model": {
                    "enable": reward_model,
                    "rollout": {"full_determinism": reward_model},
                }
            },
        }
    )


def test_rollout_determinism_is_exported_before_ray(monkeypatch):
    for name in ("VERL_FULL_DETERMINISM", "VLLM_BATCH_INVARIANT", "PYTHONHASHSEED"):
        monkeypatch.delenv(name, raising=False)

    _propagate_determinism_env(_config(rollout=True, seed=17))

    assert os.environ["VERL_FULL_DETERMINISM"] == "1"
    assert os.environ["VLLM_BATCH_INVARIANT"] == "1"
    assert os.environ["PYTHONHASHSEED"] == "17"


def test_disabled_determinism_does_not_mutate_environment(monkeypatch):
    for name in ("VERL_FULL_DETERMINISM", "VLLM_BATCH_INVARIANT", "PYTHONHASHSEED"):
        monkeypatch.delenv(name, raising=False)

    _propagate_determinism_env(_config())

    assert "VERL_FULL_DETERMINISM" not in os.environ
    assert "VLLM_BATCH_INVARIANT" not in os.environ
    assert "PYTHONHASHSEED" not in os.environ


def test_sglang_full_determinism_enables_deterministic_engine():
    config = _config(rollout=True, backend="sglang")

    _configure_backend_determinism(config)

    assert config.actor_rollout_ref.rollout.engine_kwargs.sglang.enable_deterministic_inference is True


def test_other_backends_do_not_receive_sglang_options():
    config = _config(rollout=True, backend="vllm")

    _configure_backend_determinism(config)

    assert "sglang" not in config.actor_rollout_ref.rollout.engine_kwargs


def test_relative_paths_resolve_against_the_vagen_checkout(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # launchers may run from anywhere
    (tmp_path / "local.yaml").write_text("envs: []\n")
    config = OmegaConf.create({
        "actor_rollout_ref": {"rollout": {"agent": {"agent_loop_config_path": None}}},
        "trainer": {"experiment_dir": "exps/p/e", "default_local_dir": "${trainer.experiment_dir}/ckpt"},
        "data": {"train_files": "examples/train/sokoban/train_sokoban_vision.yaml",
                 "val_files": ["local.yaml", "/abs/test.yaml"]},
    })
    _fill_vagen_paths(config)
    assert config.actor_rollout_ref.rollout.agent.agent_loop_config_path == os.path.join(
        _VAGEN_ROOT, "vagen/configs/agent_v2.yaml")
    assert os.path.exists(config.actor_rollout_ref.rollout.agent.agent_loop_config_path)
    assert config.trainer.default_local_dir == os.path.join(_VAGEN_ROOT, "exps/p/e/ckpt")
    assert config.data.train_files == os.path.join(
        _VAGEN_ROOT, "examples/train/sokoban/train_sokoban_vision.yaml")
    assert list(config.data.val_files) == [str(tmp_path / "local.yaml"), "/abs/test.yaml"]
