<h1 align="center">VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents</h1>
<!-- <p align="center" style="font-size: 30px;">
  <b>Training VLM agents with multi-turn reinforcement learning</b>
</p>
<p align="center" style="font-size: 10px;">
  <b>NeurIPS 2025</b>
</p> -->
<h3 align="center"><b>Training VLM agents with multi-turn reinforcement learning</b></h3>
<h4 align="center"><b>🔥 NeurIPS 2025 🔥</b></h4>

<p align="center" style="font-size: 16px;">
  Kangrui Wang*, Pingyue Zhang*, Zihan Wang*, Yaning Gao*, Linjie Li*, Qineng Wang, Hanyang Chen, Chi Wan, Yiping Lu, Zhengyuan Yang, Lijuan Wang, Ranjay Krishna, Jiajun Wu, Li Fei-Fei, Yejin Choi, <a href="https://manlingli.com/">Manling Li</a>
</p>
<p align="center" style="font-size: 12px;"><i>(* equal contribution)</i></p>

<p align="center">
  <a href="https://arxiv.org/abs/2510.16907"><img src="https://img.shields.io/badge/📜_Paper-B31B1B?style=for-the-badge&logo=arXiv&logoColor=white" alt="Paper"></a>
  <a href="https://vagen.readthedocs.io/en/latest"><img src="https://img.shields.io/badge/📚_Documentation-4285F4?style=for-the-badge&logoColor=white" alt="Documentation"></a>
  <a href="https://mll-lab.notion.site/vagen"><img src="https://img.shields.io/badge/📝_Blog-FF5722?style=for-the-badge&logoColor=white" alt="Blog"></a>
  <a href="https://wandb.ai/ragen-V/vagen-final/reports/VAGEN-Experiment-Log--VmlldzoxMzM2NzczNA?accessToken=c9539vj7s3yxh8qu4rykmgi1kz47935mu9pvkind70m2tt6bdin6tx263ec7yqei"><img src="https://img.shields.io/badge/📊_Experiment_Log-FB8C00?style=for-the-badge&logoColor=white" alt="Experiment Log"></a>
  <a href="https://vagen-ai.github.io/"><img src="https://img.shields.io/badge/🌐_Website-00C851?style=for-the-badge&logoColor=white" alt="Website"></a>
</p>

**VAGEN** is a reinforcement learning framework for **multi-turn VLM agents**. Beyond task success, it can reward the agent's **world model** reasoning: **StateEstimation** ("what is the current state?") and **TransitionModeling** ("what comes next?"), scored by an LLM judge. Harness, environment, model, rollout, and evaluation are separate modules, so these rewards are independent of the training algorithm.

<div style="width:100%; overflow-x:auto;">
  <table style="width:100%;">
    <tr>
      <td align="center" style="width:20%;"><br>
        <img src="https://github.com/user-attachments/assets/6d72800a-9b4d-45ec-b528-ac81efb93966" style="width:72%;"/><br>
        <img src="https://github.com/user-attachments/assets/6f283f99-fa15-4e26-9f99-6649a7d72374" style="width:72%;"/><br>
        <b>FrozenLake</b>
      </td>
      <td align="center" style="width:20%;"><br>
        <img src="https://github.com/user-attachments/assets/b364e6c9-4c2c-46d0-afca-ee42f271c59c" style="width:75%;"/><br>
        <img src="https://github.com/user-attachments/assets/65662eb0-9440-4555-9436-8b9272791ac4" style="width:75%;"/><br>
        <b>Navigation</b>
      </td>
      <td align="center" style="width:20%;"><br>
        <img src="https://github.com/user-attachments/assets/145352b5-3a9e-4248-bb94-d3fa46e6c493" style="width:80%;"/><br>
        <img src="https://github.com/user-attachments/assets/676de052-37d6-4c99-a7eb-200a58d11ed4" style="width:80%;"/><br>
        <b>Sokoban</b>
      </td>
      <td align="center" style="width:20%;"><br>
        <img src="https://github.com/user-attachments/assets/c597f17d-5c62-4319-bdaa-b7fa8e4564e1" style="width:80%;"/><br>
        <img src="https://github.com/user-attachments/assets/f61ea55c-ea79-4ead-9345-45be06d24e81" style="width:80%;"/><br>
        <b>ManiSkill</b>
      </td>
      <td align="center" style="width:20%;"><br>
        <img src="https://github.com/user-attachments/assets/8646da5f-69be-4283-a078-969f9b8f3f3b" style="width:92%;"/><br>
        <img src="https://github.com/user-attachments/assets/691b896a-ce30-4acc-ac49-af2d89452bdd" style="width:92%;"/><br>
        <b>SVG</b>
      </td>
    </tr>
  </table>
</div>

**World Modeling RL** supervises the agent's world-model reasoning explicitly (**Figure&nbsp;1**) and treats a multi-turn task as a POMDP (**Figure&nbsp;2**).

| <img src="https://github.com/user-attachments/assets/834b32fa-9bfc-4e0f-a148-99cd6fc3141e" alt="Framework Overview" height="260"> | <img src="https://github.com/user-attachments/assets/d99ee757-ecd1-433c-8a6d-981bf383748e" alt="POMDP Formulation" height="260"> |
|:--:|:--:|
| <sub><b>Figure 1.</b> Overview of the VAGEN framework.</sub> | <sub><b>Figure 2.</b> POMDP formulation of multi-turn VLM agentic tasks.</sub> |


## News
**[2026/08]** Moved to verl 0.9.0 and split the environment and harness layers. The previous codebase is tagged [`vagen-lite-verl-v0.6.1-final`](https://github.com/mll-lab-nu/VAGEN/tree/vagen-lite-verl-v0.6.1-final).

**[2026/02]** `main` is now VAGEN-Lite. The previous full-featured release is tagged [`vagen-legacy`](https://github.com/mll-lab-nu/VAGEN/tree/refs/tags/vagen-legacy).

**[2025/12]** Released VAGEN-Lite, a lightweight reimplementation on the verl agent loop (tag [`vagen-lite`](https://github.com/mll-lab-nu/VAGEN/tree/refs/tags/vagen-lite)).

**[2025/09]** VAGEN is accepted at NeurIPS 2025.

**[2025/04]** Modular environments and services: see [Creating Environments](./docs/customize/environment.md) and [Creating Services](./vagen/envs/_common/remote/README.md) (environments hosted in a separate process).

**[2025/03]** Released VAGEN.

## Installation

Requires Python 3.12 and a CUDA 13 driver. See [Installation](docs/get-started/installation.md) for GPU
sizing and engine options.

```bash
conda create -n vagen python=3.12 -y
conda activate vagen
git clone https://github.com/mll-lab-nu/VAGEN.git
cd VAGEN
bash scripts/install.sh  # SGLang 0.5.13 (default)
```

`scripts/install.sh` checks out the pinned `verl` submodule (the verl 0.9 fork
[JamesKrW/verl `vagen-main`](https://github.com/JamesKrW/verl/tree/vagen-main)) and installs
the CUDA 13 stack: Torch 2.11.0, SGLang 0.5.13, Transformers 5.8.1, and TransferQueue 0.1.9 (only used with
`trainer.use_v1=true`). It is safe to re-run; `SKIP_ENGINE=1` keeps and verifies an existing
rollout engine. For vLLM:

```bash
BACKEND=vllm bash scripts/install.sh    # vLLM 0.22.0
```

Keep vLLM and SGLang in separate environments (their `flashinfer` builds conflict).
Training examples default to SGLang; pick vLLM explicitly.

Environments (`vagen/configs/env_registry.yaml`): `Sokoban`, `FrozenLake`, `SpatialGym`,
`PrimitiveSkill`, and `RemoteEnv` (used by Navigation). Extra setup is needed for
[spatial_gym](vagen/envs/spatial_gym/README.md) (dataset),
[navigation](vagen/envs/navigation/README.md) (AI2-THOR), and
[primitive_skill](vagen/envs/primitive_skill/README.md) (ManiSkill).

All environments expect
`<perception>...</perception><reasoning>...</reasoning><prediction>...</prediction><answer>...</answer>`,
or the compact `<think>...</think><answer>...</answer>`; see
[Environments](docs/environments/index.md).


## Quick Start

```bash
wandb login
# Self-hosted W&B:
# WANDB_BASE_URL=https://your-wandb-host wandb login --host https://your-wandb-host
```

### Training

```bash
cd VAGEN

# Qwen2.5-VL: concat / no-concat / compact
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
bash examples/train/sokoban/train_ppo_no_concat_qwen25vl3b.sh
bash examples/train/sokoban/train_default_gae_compact_qwen25vl3b.sh

# Qwen2.5-VL: state reward -- LLM judge (started by the script) / exact bi-level GAE recipe
# (the bi-level script header explains how to switch it to a judge)
bash examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh
bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh

# Any hydra override can be appended, e.g. more GPUs and another seed
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh trainer.n_gpus_per_node=8 seed=2

# Qwen3-VL, Qwen3.5 non-thinking, InternVL3.5 and GLM-4.6V-Flash accept
# HARNESS=concat|no_concat|compact (concat is the default).
HARNESS=concat bash examples/train/sokoban/train_default_gae_qwen3vl4b.sh
HARNESS=concat bash examples/train/sokoban/train_default_gae_qwen35_4b.sh
HARNESS=concat bash examples/train/sokoban/train_default_gae_internvl35_2b.sh
HARNESS=concat bash examples/train/sokoban/train_default_gae_glm46v_flash.sh

# Qwen3.5 native thinking (concat)
bash examples/train/sokoban/train_default_gae_qwen35_4b_think.sh

# Validation only, without starting training
bash examples/train/sokoban/train_default_gae_internvl35_2b.sh \
  trainer.val_only=true trainer.save_freq=-1 trainer.test_freq=-1
```

See [Configuration](docs/reference/configuration.md) for harnesses, estimators, model flags, and
state rewards. Training uses verl's V0 trainer by default; append
`trainer.use_v1=true full_determinism=False` for V1 `colocate_async`
([Colocated asynchronous training](docs/guides/async-training.md)).

### Evaluation

```bash
cd VAGEN

# SGLang (default)
MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
  bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh

# A hosted model on OpenRouter (export OPENROUTER_API_KEY)
bash examples/evaluate/sokoban/run_eval.sh
```

Each environment has `sglang/` and `vllm/` launchers; see [Evaluation](vagen/evaluation/README.md).

## Repository Layout

```text
vagen/
├── algorithms/              # advantage algorithms and registry
├── envs/                    # environment facade, shared contracts, implementations
├── harness/                 # context-policy facade and implementations
├── models/                  # model-family adaptation
├── rollout/                 # framework-independent episode execution
├── evaluation/              # standalone evaluation and backend plugins
└── training/                # verl agent-loop and trainer integration
```

Each extension package (`envs`, `harness`, `algorithms`) has a `_common/` directory for
shared contracts and one directory per implementation; import through the package
(`vagen.envs`, ...). Shared reward code is in `vagen/envs/_common/rewards/`; an
environment's own reward spec stays in that environment's directory.

## Custom Environment

1. Subclass `GymImageEnv` (`from vagen.envs import GymImageEnv`); see
   [`sokoban_env.py`](vagen/envs/sokoban/sokoban_env.py).
2. Register it in `vagen/configs/env_registry.yaml`.
3. Write train/val configs, e.g. from
   [`train_sokoban_vision.yaml`](examples/train/sokoban/train_sokoban_vision.yaml) and
   [`test_sokoban_vision.yaml`](examples/train/sokoban/test_sokoban_vision.yaml).
4. Copy a training script such as
   [`train_default_gae_qwen25vl3b.sh`](examples/train/sokoban/train_default_gae_qwen25vl3b.sh).

Details: [Custom Environment](docs/customize/environment.md).

## Custom Advantage Estimator

Add an estimator under `vagen/algorithms/<name>/` and import it from the
[`vagen.algorithms`](vagen/algorithms/__init__.py) facade:

```python
from vagen.algorithms import AdvantageInputs, AdvantageOutputs, advantage_estimator

@advantage_estimator("my_estimator", needs_critic=True)
def my_estimator(inputs: AdvantageInputs):
    returns = inputs.rewards
    advantages = (returns - inputs.values) * inputs.response_mask
    return AdvantageOutputs(advantages=advantages, returns=returns)
```

Select it in a training command with `algorithm.adv_estimator=my_estimator`. See
[`inputs.py`](vagen/algorithms/_common/inputs.py) for the available inputs and the
implementation directories under [`vagen/algorithms`](vagen/algorithms/) for examples.

## Custom Harness

A **harness** is the agent loop: it owns the message list, calls `client.create(messages)`,
and steps the environment until it terminates or truncates. `concat`, `no_concat`, and
`compact` differ only in how they build the message list. A harness never touches token
masks, verl rows, or rewards, so **any `BaseEnv` or `BaseHarness` subclass works in both
training and evaluation unchanged.**

```python
from vagen.harness import BaseHarness, register_harness

@register_harness("mine")
class MyHarness(BaseHarness):
    #: Whether one episode can end up in more than one row. The trainer asks the harness
    #: rather than keeping a list of the ones it knows, and pairs the estimator accordingly.
    splits_episode_across_rows = True

    async def run_episode(self, client, env):
        observation, _ = await env.reset()
        messages = [await env.system_prompt(), observation]
        while True:
            response = await client.create(messages)
            observation, reward, terminated, truncated, info = await env.step(response)
            if terminated or truncated:
                return
            messages.extend([
                {"role": "assistant", "content": response.text},
                observation,
            ])
```

Both training and evaluation read a `harness` key (a registered name or an import path):

```yaml
# training -- vagen/configs/vagen_multiturn.yaml, or a -o override
trainer:
  harness: mine
  # each verl worker must import your module, or the name is unknown:
  #   actor_rollout_ref.model.external_lib=mypkg.harnesses
```

```yaml
# evaluation -- examples/evaluate/<env>/config.yaml
envs:
  - name: Sokoban
    harness: mypkg.harnesses:MyHarness   # an import path, not a bare name
```

Evaluation has no `external_lib`, so nothing imports your module and a bare `harness: mine`
fails with `unknown harness 'mine'`. Use the import path; VAGEN imports it for you.

## More Customization

See the [Documentation](https://vagen.readthedocs.io/) for more customization options:

- [Custom Filter](https://vagen.readthedocs.io/en/latest/customize/filter/) — Trajectory filtering (e.g., Reward Variance (RV) filter in [RAGEN](https://github.com/RAGEN-AI/RAGEN))
- [Custom Metric](https://vagen.readthedocs.io/en/latest/customize/metric/) — Add W&B logging metrics
- [Configuration](https://vagen.readthedocs.io/en/latest/reference/configuration/) — Training configuration reference

## Useful Configs
Training defaults are in `vagen/configs/vagen_multiturn.yaml`.

### No Concat Mode
```yaml
# no_concat: the input is the system prompt + the current observation
trainer:
  harness: no_concat        # concat | no_concat | compact
  model_adapter: auto       # detects qwen | internvl | glm; verl remains the transport

# no_concat/compact split an episode across rows, so the estimator must stitch rows back
# together; verl's `gae`/`grpo` don't, and the trainer refuses them at startup.
algorithm:
  adv_estimator: default_gae       # or turn_level_gae | token_level_gae | trajectory_grpo
  # default_gae: the whole episode reward on the last token (vanilla baseline)

```

### Image Logging
```yaml
# With a training rollout dir set, this also dumps every training image: watch disk usage.
trainer:
  log_image:
    enable: false      # save rollout/validation images to disk
    max_pending: 2     # max concurrent async image dump tasks
    png_compress_level: 0  # PNG compression (0 = fastest, 9 = smallest)
```

### HuggingFace Hub Upload
```yaml
# export HF_TOKEN=xxx
huggingface_hub:
  hf_save_freq: null   # upload every N steps (must be a multiple of trainer.save_freq); null = disabled
  repo_id: vagen-training   # default; a bare name means <your account>/vagen-training
  private: false
```

### Training Data Filtering
```yaml
filter:
  name: reward_variance_top_p   # registered by vagen.training.filters
  filter_kwargs:
    top_p: 0.9
  enable: False                 # recommended for GRPO
```


## Known Issues & Fixes
See [Troubleshooting](docs/reference/troubleshooting.md)

## Citation

If you find our framework and paper useful, we appreciate it if you could cite our work:

```bibtex
@inproceedings{wang2025vagen,
  title={VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents},
  author={Kangrui Wang and Pingyue Zhang and Zihan Wang and Yaning Gao and Linjie Li and Qineng Wang and Hanyang Chen and Chi Wan and Yiping Lu and Zhengyuan Yang and Lijuan Wang and Ranjay Krishna and Jiajun Wu and Li Fei-Fei and Yejin Choi and Manling Li},
  booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year={2025},
  url={https://arxiv.org/abs/2510.16907}
}
```
