# Custom environment

Add your own multi-turn task when the [built-in environments](../reference/environments.md)
do not cover it. You write one async class, register it by name, and point a dataset YAML
at it. Training and evaluation build the environment the same way.

Put each environment in its own package, `vagen/envs/<name>/`. Shared contracts and helpers
live in `vagen/envs/_common/`; import from it, but keep environment-specific logic out of it.

## The contract

Subclass `GymImageEnv` (imported from `vagen.envs`) and implement four async methods:

| Method | Returns | Notes |
|---|---|---|
| `system_prompt()` | `obs` | The standing instructions. Called after the first `reset`. |
| `reset(seed)` | `(obs, info)` | Start an episode. The same seed must give the same episode. |
| `step(action_str)` | `(obs, reward, done, info)` | `action_str` is the model's raw text for one turn. |
| `close()` | `None` | Release renderers, subprocesses, GPU memory. |

Every observation is a dict:

```python
{"obs_str": "Current state:\n<image>\n", "multi_modal_input": {"<image>": [pil_image]}}
```

- `obs_str` is the text. Each `<image>` placeholder marks where one image goes.
- `multi_modal_input` is optional. When present, the number of `<image>` placeholders must
  equal the number of images. Only the `<image>` key is supported.
- A text-only observation is just `{"obs_str": "..."}`.

`reward` is a float for this turn. `done` is `true` when the task ends (solved or failed).
Do not enforce a turn limit yourself: `max_turns` in the dataset YAML wraps your
environment and reports the cutoff as truncation, not termination.

The framework reads these `info` keys:

| Key | Type | Effect |
|---|---|---|
| `success` (or `is_success`) | bool | Episode success; drives `traj_success` and eval `success_rate`. |
| `format_correct` | bool | Whether the turn was well formed; logged as the format-correct rate. |
| `rollout_metadata` | dict | Optional static episode facts saved with the rollout, not shown to the model. |

Do not set `info["truncated"]`; `max_turns` owns it. Other keys are free for your own use.
An exception raised from `step` ends only that episode (evaluation records it as
`finish_reason: env_error`); the rest of the batch continues.

## Minimal example

`LineWalk` puts an agent `A` and a goal `G` on a line of cells. The model answers with
`left` / `right` actions, and the episode ends when `A` reaches `G`:

```python title="vagen/envs/linewalk/linewalk_env.py"
import numpy as np

from vagen.envs import GymImageEnv
from vagen.envs._common.response_format import parse_actions, parse_free_think_sections

PARSERS = {"free_think": parse_free_think_sections}


class LineWalk(GymImageEnv):
    def __init__(self, env_config):
        super().__init__(env_config)
        self.size = env_config.get("size", 7)
        self.pos = self.goal = 0

    async def system_prompt(self):
        return {"obs_str": (
            "You control agent A on a line of cells. Reach the goal G.\n"
            "Valid actions: left, right. Give up to 3, separated by ','.\n"
            "Respond exactly in this format: <think>...</think><answer>...</answer>"
        )}

    async def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.pos, self.goal = (int(x) for x in rng.choice(self.size, 2, replace=False))
        return self._obs(), {}

    async def step(self, action_str):
        parsed = parse_actions(action_str, PARSERS, "free_think", ",", 3)
        actions = parsed["actions"] if parsed["format_correct"] else []
        done = False
        for action in actions:
            if action not in ("left", "right"):
                break
            self.pos = min(max(self.pos + (1 if action == "right" else -1), 0), self.size - 1)
            if done := self.pos == self.goal:
                break
        reward = float(done) + (0.02 if parsed["format_correct"] else 0.0)
        return self._obs(), reward, done, {**parsed, "success": done}

    async def close(self):
        pass

    def _obs(self):
        cells = ["A" if i == self.pos else "G" if i == self.goal else "_" for i in range(self.size)]
        return {"obs_str": " ".join(cells)}
```

To show an image instead, return `{"obs_str": "...<image>...", "multi_modal_input": {"<image>": [img]}}`
with a PIL image. If your environment wraps blocking code (a simulator, a renderer), run it
with `await asyncio.to_thread(...)` so it does not stall other episodes.

### Reuse the shared response parser

`vagen/envs/_common/response_format.py` holds the parsers every built-in environment uses:
`parse_free_think_sections`, `parse_wm_sections` (the `WM_FORMAT` shape), and
`parse_answer_sections`. Their exact rules are in
[Response-format rules](../reference/environments.md#response-format-rules).

`parse_actions(response, parsers, prompt_format, action_sep, max_actions)` returns
`actions` (lower-cased), `format_correct`, and the section contents (`perception_content`,
`reasoning_content`, `prediction_content`, `action_content`). The parser salvages actions
even from malformed output, so check `format_correct` before acting on them, as `LineWalk` does.

## Register the environment

Add one line to `vagen/configs/env_registry.yaml`. The key is the name your YAMLs use; the
value is the import path of the class:

```yaml title="vagen/configs/env_registry.yaml"
env_registry:
  # ...existing entries...
  LineWalk: vagen.envs.linewalk.linewalk_env.LineWalk
```

Training and evaluation both read this file. The class is imported only when a run uses it.

## Train on it

A dataset YAML lists environment specs; `config:` is passed to your constructor as
`env_config`. See [Dataset YAML](../reference/dataset.md) for every key.

```yaml title="examples/train/linewalk/train_linewalk.yaml"
envs:
  - name: LineWalk            # key in env_registry.yaml
    n_envs: 10000
    data_source: linewalk     # label for logging
    seed: [1, 10000, 1]       # inclusive range, each seed used at most once
    max_turns: 5
    response_length_per_turn: 512
    max_env_response_per_turn: 256
    config:
      size: 7
```

For validation, write a second YAML with disjoint seeds and `data_source: linewalk_dev`;
the `_dev` suffix makes it the [best-actor](../guides/training.md#best-actor) split. Then
point any shipped launcher at your files:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    data.train_files=examples/train/linewalk/train_linewalk.yaml \
    data.val_files=examples/train/linewalk/dev_linewalk.yaml \
    trainer.experiment_name=linewalk_default_gae
```

## Optional: state reward

To reward the agent for describing the world correctly, set a `STATE_REWARD_SPEC` class
attribute and use the `wm` format. Inheriting the `HasStateReward` mixin (from `vagen.envs`)
is optional; only the `STATE_REWARD_SPEC` attribute counts. Turning `state_reward` on for an
environment without a spec raises a `ValueError` when the environment is built. See
[State reward](../guides/state-reward.md#add-state-reward-to-a-custom-environment).

## Optional: run the environment as a server

Run the environment in its own process when it needs dedicated GPUs, conflicting
dependencies, or a blocking backend. Write a handler that creates your environment and
serve it over HTTP:

```python title="vagen/envs/linewalk/serve.py"
import uvicorn

from vagen.envs._common.remote.handler import BaseGymHandler
from vagen.envs._common.remote.service import GymService
from vagen.envs.linewalk.linewalk_env import LineWalk


class LineWalkHandler(BaseGymHandler):
    async def create_env(self, env_config):
        return LineWalk(env_config)


if __name__ == "__main__":
    app = GymService(LineWalkHandler(session_timeout=600.0)).build()
    uvicorn.run(app, host="0.0.0.0", port=8000, workers=1)
```

Then name the [`RemoteEnv`](../reference/environments.md#remoteenv) client in your dataset
YAML. It consumes its own keys and forwards every other `config:` key to `create_env`:

```yaml
envs:
  - name: RemoteEnv
    # ...n_envs, data_source, seed, max_turns as above
    config:
      base_urls: "http://localhost:8000"   # a string or a list of URLs
      size: 7                              # forwarded to LineWalk
```

See `vagen/envs/primitive_skill/serve.py` for a multi-GPU server and
`vagen/envs/_common/remote/README.md` for the protocol.

## Smoke test

Drive the class directly first. This needs no GPU or model:

```python title="smoke_linewalk.py"
import asyncio

from vagen.envs.linewalk.linewalk_env import LineWalk


async def main():
    env = LineWalk({})
    obs, _ = await env.reset(seed=0)
    print(obs["obs_str"])
    print(await env.step("no tags at all"))  # reward 0.0, format_correct False
    action = "right" if env.goal > env.pos else "left"
    print(await env.step(f"<think>Go {action}.</think><answer>{action}</answer>"))
    await env.close()


asyncio.run(main())
```

Then run one validation pass on the real stack with the launcher you will train with. It
exercises the prompt, parser, images, and harness together:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    data.train_files=examples/train/linewalk/train_linewalk.yaml \
    data.val_files=examples/train/linewalk/dev_linewalk.yaml \
    trainer.val_only=true trainer.save_freq=-1 trainer.test_freq=-1
```

To score a model without training, see [Evaluation](../guides/evaluation.md).
