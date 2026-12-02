# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other mpain.
"""

import logging
import os
import socket

import hydra
import ray
from omegaconf import OmegaConf

from verl.experimental.reward_loop import migrate_legacy_reward_impl
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.trainer.distillation import is_distillation_enabled
from vagen.training.trainer.ppo_trainer import VagenPPOTrainer
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device, is_cuda_available
from verl.utils.import_utils import load_class_from_fqn


logger = logging.getLogger(__name__)

_V0_MANAGER = "vagen.training.agent_loop.multi_output.MultiOutputAgentLoopManager"
_V1_MANAGER = "vagen.training.agent_loop.tq.VagenAgentLoopManagerTQ"


_VAGEN_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# sglang's VLM embedding cache can serve stale image embeddings after a weight sync.
# Set before Ray starts so every worker inherits it.
os.environ.setdefault("SGLANG_VLM_CACHE_SIZE_MB", "0")


def _fill_vagen_paths(config) -> None:
    """Make relative paths absolute so launchers work from any cwd.

    A relative experiment directory is placed under the VAGEN checkout; a relative data
    yaml is taken from the cwd if it exists there and from the VAGEN checkout otherwise. Ray workers do not
    share the driver's cwd, and verl would look for a relative agent-loop config inside
    the verl package, so all of these are resolved here, on the driver.
    """
    def absolute(path):
        if os.path.isabs(path) or os.path.exists(path):
            return os.path.abspath(path)
        return os.path.join(_VAGEN_ROOT, path)

    agent_path = "actor_rollout_ref.rollout.agent.agent_loop_config_path"
    if not OmegaConf.select(config, agent_path):
        OmegaConf.update(config, agent_path,
                         os.path.join(_VAGEN_ROOT, "vagen/configs/agent_v2.yaml"), force_add=True)
    exp_dir = OmegaConf.select(config, "trainer.experiment_dir")
    if exp_dir and not os.path.isabs(exp_dir):
        OmegaConf.update(config, "trainer.experiment_dir", os.path.join(_VAGEN_ROOT, exp_dir))
    for key in ("data.train_files", "data.val_files"):
        files = OmegaConf.select(config, key)
        if isinstance(files, str):
            OmegaConf.update(config, key, absolute(files))
        elif files is not None:
            OmegaConf.update(config, key, [absolute(f) for f in files])


@hydra.main(config_path="../configs", config_name="vagen_multiturn", version_base=None)
def main(config):
    """Main entry point for PPO training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    _fill_vagen_paths(config)
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)
    config = migrate_legacy_reward_impl(config)
    if _prepare_trainer_mode(config):
        # V0's TaskRunner validates inside its Ray actor; TaskRunnerV1 does not.
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )
    run_ppo(config)


def _prepare_trainer_mode(config) -> bool:
    """Select the matching VAGEN manager and TQ runtime for V0 or V1; return use_v1."""
    use_v1 = bool(config.trainer.get("use_v1", False))
    manager_path = "actor_rollout_ref.rollout.agent.agent_loop_manager_class"
    current_manager = OmegaConf.select(config, manager_path)
    if use_v1:
        mode = str(config.trainer.v1.trainer_mode)
        if mode != "colocate_async":
            raise ValueError(
                "VAGEN's V1 integration currently requires "
                "trainer.v1.trainer_mode=colocate_async"
            )
        if bool(config.actor_rollout_ref.rollout.get("full_determinism", False)):
            raise ValueError(
                "actor_rollout_ref.rollout.full_determinism is not supported with "
                "trainer.use_v1=True: colocate_async completes episodes out of order and "
                "its prompt uids are random, so stable episode ids would collide. "
                "Pass full_determinism=False (vagen_multiturn.yaml turns it on)."
            )
        _bound_v1_staleness(config)
        config.transfer_queue.enable = True
        config.actor_rollout_ref.rollout.free_cache_engine = True
        if current_manager in (None, _V0_MANAGER):
            OmegaConf.update(config, manager_path, _V1_MANAGER, merge=False, force_add=True)
    else:
        config.transfer_queue.enable = False
        # The separated V0 trainer performs its first weight sync before putting
        # SGLang to sleep; cache offload makes that transition invalid on this path.
        # The shipped default is already False, so True here was asked for explicitly.
        if bool(config.actor_rollout_ref.rollout.get("free_cache_engine", False)):
            logger.warning(
                "actor_rollout_ref.rollout.free_cache_engine=True is not supported by the V0 "
                "trainer and is forced to False; set trainer.use_v1=True to use cache offload"
            )
        config.actor_rollout_ref.rollout.free_cache_engine = False
        if current_manager in (None, _V1_MANAGER):
            OmegaConf.update(config, manager_path, _V0_MANAGER, merge=False, force_add=True)
    return use_v1


def _bound_v1_staleness(config) -> None:
    """Make verl's replay buffer enforce VAGEN's ``max_inflight_steps`` too.

    VAGEN cancels in-flight groups older than ``max_inflight_steps`` at each step begin,
    which only saves compute: a group that completes between two checks reaches the
    replay buffer, whose own ``max_off_policy_threshold`` (verl default 8) decides
    whether it is trained on. Both use the same span, ``step - submitted_step + 1``, so
    lowering the buffer's threshold to the same value makes the bound hold for every
    sampled group. verl's ``wait`` strategy blocks for stale groups to finish instead,
    which is the opposite of cancelling them.
    """
    max_inflight = int(
        OmegaConf.select(config, "trainer.v1.colocate_async.max_inflight_steps", default=0) or 0
    )
    if max_inflight <= 0:
        return
    strategy = OmegaConf.select(config, "trainer.v1.sampler.max_off_policy_strategy", default="drop")
    if strategy != "drop":
        raise ValueError(
            "trainer.v1.colocate_async.max_inflight_steps cancels stale groups, which "
            f"contradicts trainer.v1.sampler.max_off_policy_strategy={strategy}; "
            "set max_inflight_steps=0 to use it"
        )
    threshold_path = "trainer.v1.sampler.max_off_policy_threshold"
    threshold = OmegaConf.select(config, threshold_path, default=None)
    if threshold is None or int(threshold) > max_inflight:
        OmegaConf.update(config, threshold_path, max_inflight, merge=False, force_add=True)


def _propagate_determinism_env(config) -> None:
    """Export deterministic settings before Ray snapshots the driver environment."""
    rollout_cfg = config.actor_rollout_ref.rollout
    rm_rollout_cfg = config.reward.reward_model.rollout
    if rollout_cfg.full_determinism or (
        config.reward.reward_model.enable and rm_rollout_cfg.full_determinism
    ):
        os.environ["VERL_FULL_DETERMINISM"] = "1"
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
        os.environ["PYTHONHASHSEED"] = str(rollout_cfg.seed)


def _configure_backend_determinism(config) -> None:
    """Turn the rollout's determinism contract into backend engine settings."""
    rollout_cfg = config.actor_rollout_ref.rollout
    if not rollout_cfg.full_determinism:
        return
    if str(rollout_cfg.get("name", "")) == "sglang":
        OmegaConf.update(
            config,
            "actor_rollout_ref.rollout.engine_kwargs.sglang.enable_deterministic_inference",
            True,
            merge=True,
            force_add=True,
        )


# Define a function to run the PPO-like training process
def run_ppo(config, task_runner_class=None) -> None:
    """Initialize Ray cluster and run distributed PPO training process.

    Args:
        config: Training configuration object containing all necessary parameters
                for distributed PPO training including Ray initialization settings,
                model paths, and training hyperparameters.
        task_runner_class: For recipe to change TaskRunner.
    """
    # Match verl's entrypoint: determinism has to be exported before ray.init(),
    # otherwise the driver sees the configured seed while every Ray worker inherits
    # VERL_FULL_DETERMINISM=0 and may route or sample requests nondeterministically.
    _propagate_determinism_env(config)
    _configure_backend_determinism(config)

    # Build the runtime environment even when the caller initialized Ray. Driver
    # environment changes made above are not retroactively inherited by an existing
    # Ray job, so the TaskRunner actor must receive them explicitly.
    default_runtime_env = get_ppo_ray_runtime_env(config)
    ray_init_kwargs = config.ray_kwargs.get("ray_init", {})
    runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

    if config.transfer_queue.enable:
        runtime_env_vars = runtime_env_kwargs.get("env_vars", {})
        runtime_env_vars["TRANSFER_QUEUE_ENABLE"] = "1"
        runtime_env_kwargs["env_vars"] = runtime_env_vars

    runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)

    # Check if Ray is not initialized
    if not ray.is_initialized():
        # Initialize Ray with a local cluster configuration. `num_cpus` specifies the
        # number of CPU cores Ray can use, obtained from the configuration.
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    if task_runner_class is None:
        runner_cls = TaskRunnerV1 if bool(config.trainer.get("use_v1", False)) else TaskRunner
        # Please make sure the main task is not scheduled on the head node.
        task_runner_class = ray.remote(num_cpus=1)(runner_cls)

    # Create a remote instance of the TaskRunner class, and
    # Execute the `run` method of the TaskRunner instance remotely and wait for it to complete
    if (
        is_cuda_available
        and config.global_profiler.tool == "nsys"
        and config.global_profiler.get("steps") is not None
        and len(config.global_profiler.get("steps", [])) > 0
    ):
        from verl.utils.import_utils import is_nvtx_available

        assert is_nvtx_available(), "nvtx is not available in CUDA platform. Please 'pip3 install nvtx'"
        nsight_options = OmegaConf.to_container(
            config.global_profiler.global_tool_config.nsys.controller_nsight_options
        )
        task_runtime_env = OmegaConf.merge(runtime_env, {"nsight": nsight_options})
        runner = task_runner_class.options(
            runtime_env=OmegaConf.to_container(task_runtime_env)
        ).remote()
    else:
        runner = task_runner_class.options(
            runtime_env=OmegaConf.to_container(runtime_env)
        ).remote()
    ray.get(runner.run.remote(config))

    # [Optional] get the path of the timeline trace file from the configuration, default to None
    # This file is used for performance analysis
    timeline_json_file = config.ray_kwargs.get("timeline_json_file", None)
    if timeline_json_file:
        ray.timeline(filename=timeline_json_file)


class TaskRunnerV1:
    """Build VAGEN's trainer and TQ agent-loop adapter inside one Ray actor."""

    def __init__(self):
        self.config = None
        self.trainer = None
        self.agent_loop_manager = None

    def _init_agent_loop_manager(self):
        manager_fqn = (
            self.config.actor_rollout_ref.rollout.get("agent", {}).get(
                "agent_loop_manager_class"
            )
            or _V1_MANAGER
        )
        manager_cls = load_class_from_fqn(manager_fqn, "AgentLoopManager")
        self.agent_loop_manager = manager_cls.create(
            config=self.config,
            llm_client=self.trainer.get_llm_client(),
            teacher_client=self.trainer.get_teacher_client(),
            reward_loop_worker_handles=self.trainer.get_reward_handles(),
        )

    def run(self, config):
        from packaging.version import InvalidVersion, Version
        from pprint import pprint

        import transfer_queue as tq
        from verl.utils.logging_utils import configure_verl_logging

        from vagen.training.trainer.v1 import VagenPPOTrainerColocateAsync

        version = getattr(tq, "__version__", "0")
        try:
            version_supported = Version(version) >= Version("0.1.9")
        except InvalidVersion:
            version_supported = False
        if not version_supported:
            raise RuntimeError(
                f"VAGEN colocate_async requires transfer_queue>=0.1.9, found {version}"
            )

        configure_verl_logging()
        config.transfer_queue.enable = True
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)
        self.config = config

        tq.init(config.transfer_queue)
        succeeded = False
        try:
            self.trainer = VagenPPOTrainerColocateAsync(config=config)
            self.trainer.init()
            self._init_agent_loop_manager()
            self.trainer.fit(self.agent_loop_manager)
            succeeded = True
        finally:
            try:
                manager = self.agent_loop_manager
                if manager is not None and hasattr(manager, "cancel_all"):
                    try:
                        manager.cancel_all()
                    except Exception:  # noqa: BLE001 - preserve the training exception
                        logger.exception("Could not settle VAGEN rollout tasks during shutdown")
            finally:
                try:
                    tracking = getattr(self.trainer, "logger", None)
                    if tracking is not None:
                        tracking.finish(exit_code=0 if succeeded else 1)
                finally:
                    tq.close()


class TaskRunner:
    """Ray remote class for executing distributed PPO training tasks.

    This class encapsulates the main training logic and runs as a Ray remote actor
    to enable distributed execution across multiple nodes and GPUs.

    Attributes:
        role_worker_mapping: Dictionary mapping Role enums to Ray remote worker classes
        mapping: Dictionary mapping Role enums to resource pool IDs for GPU allocation
    """

    def __init__(self):
        self.role_worker_mapping = {}
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        """Add actor rollout worker using the unified model engine implementation."""
        from verl.single_controller.ray import RayWorkerGroup
        from verl.trainer.ppo.ray_trainer import Role
        from verl.workers.engine_workers import ActorRolloutRefWorker

        actor_rollout_cls = ActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup

        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        # Ref policy is fused into ActorRolloutRefWorker unless LoRA is used with a dedicated ref model.
        if need_reference_policy(config) and not ref_in_actor:
            role = Role.ActorRolloutRef
        else:
            role = Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(actor_rollout_cls)
        self.mapping[role] = "global_pool"
        return actor_rollout_cls, ray_worker_group_cls

    def add_critic_worker(self, config):
        """Add critic worker to role mapping using the unified model engine implementation."""
        from verl.trainer.ppo.ray_trainer import Role
        from verl.workers.engine_workers import TrainingWorker

        # The model-engine TrainingWorker handles all critic backends (fsdp/fsdp2/megatron/...)
        # internally based on ``config.critic.strategy``.
        self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
        self.mapping[Role.Critic] = "global_pool"

    def init_resource_pool_mgr(self, config):
        """Initialize resource pool manager."""

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")

            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node

        distillation_config = config.get("distillation")
        if is_distillation_enabled(distillation_config):
            if distillation_config.n_gpus_per_node <= 0:
                raise ValueError("config.distillation.n_gpus_per_node must be greater than 0")
            if distillation_config.nnodes <= 0:
                raise ValueError("config.distillation.nnodes must be greater than 0")

            teacher_pool = [distillation_config.n_gpus_per_node] * distillation_config.nnodes
            resource_pool_spec["teacher_pool"] = teacher_pool

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager

        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)
        return resource_pool_manager

    def add_reward_model_resource_pool(self, config):
        """Add reward model worker if enabled."""
        from verl.trainer.ppo.ray_trainer import Role

        if config.reward.reward_model.enable:
            # we do not use reward model workers, so we only register reward model in resource pool
            # without continue to register reward model worker in role mapping
            if config.reward.reward_model.enable_resource_pool:
                self.mapping[Role.RewardModel] = "reward_pool"
            else:
                self.mapping[Role.RewardModel] = "global_pool"

    def add_teacher_model_resource_pool(self, config):
        """Add teacher model worker if enabled."""
        from verl.trainer.ppo.ray_trainer import Role

        if is_distillation_enabled(config.get("distillation")):
            # we do not use teacher model workers, so we only register teacher model in resource pool
            # without registering a teacher model worker in role-worker mapping
            self.mapping[Role.TeacherModel] = "teacher_pool"

    def add_ref_policy_worker(self, config, ref_policy_cls):
        """Ref policy is fused into ActorRolloutRefWorker in the unified model engine.

        Kept for backward compatibility with subclasses that still invoke it; the method
        is now a no-op because the reference policy lives on the same worker group as
        the actor/rollout.
        """
        return

    def run(self, config):
        """Execute the main PPO training workflow.

        This method sets up the distributed training environment, initializes
        workers, datasets, and reward functions, then starts the training process.

        Args:
            config: Training configuration object containing all parameters needed
                   for setting up and running the PPO training process.
        """
        # Print the initial configuration. `resolve=True` will evaluate symbolic values.
        from pprint import pprint

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        print(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)

        self.add_reward_model_resource_pool(config)

        self.add_teacher_model_resource_pool(config)

        # Add a reference policy worker if KL loss or KL reward is used.
        self.add_ref_policy_worker(config, actor_rollout_cls)

        # validate config
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        # Download the checkpoint from HDFS to the local machine.
        # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )

        # Instantiate the tokenizer and processor.
        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        # Used for multimodal LLM, could be None
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.utils.dataset.rl_dataset import collate_fn

        # Create training and validation datasets.
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            is_train=True,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        # Initialize the PPO trainer.
        trainer = VagenPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        # Initialize the workers of the trainer.
        trainer.init_workers()

        # Start the training process.
        trainer.fit()


def create_rl_dataset(data_paths, data_config, tokenizer, processor, is_train=True, max_samples: int = -1):
    """Create a dataset.

    Arguments:
        data_paths: List of paths to data files.
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """

    from verl.utils.dataset.rl_dataset import get_dataset_class

    # Get the dataset class
    dataset_cls = get_dataset_class(data_config)

    # Instantiate the dataset using the determined dataset class
    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
        max_samples=max_samples,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import SequentialSampler

    # torch.utils.data.RandomSampler could not recover properly
    from torchdata.stateful_dataloader.sampler import RandomSampler

    # Use a sampler to facilitate checkpoint resumption.
    # If shuffling is enabled in the data configuration, create a random sampler.
    if data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        seed = data_config.get("seed")
        if seed is not None:
            train_dataloader_generator.manual_seed(seed)
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        # If shuffling is disabled, use a sequential sampler to iterate through the dataset in order.
        sampler = SequentialSampler(data_source=dataset)

    return sampler


if __name__ == "__main__":
    main()
