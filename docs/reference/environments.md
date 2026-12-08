# Built-in environments

This page lists the environments VAGEN ships, their prompt formats, response-format rules,
and the keys each accepts under `envs[].config` in a [dataset YAML](dataset.md). Shipped
recipes in `examples/train/<env>/` and `examples/evaluate/<env>/` often override the
defaults below.

## Overview

| Environment | Dataset `name` | Observation | Prerequisites | State reward |
|---|---|---|---|---|
| Sokoban | `Sokoban` | `text` (default) or `vision` | none | yes (judge or exact) |
| FrozenLake | `FrozenLake` | `text` (default) or `vision` | none | yes (judge or exact) |
| PrimitiveSkill | `RemoteEnv` (task in `config.env_id`) | `vision` (default) or `text` | ManiSkill env server | no |
| Navigation | `RemoteEnv` (task set in `config.eval_set`) | `vision` (egocentric RGB) | AI2-THOR env server | no |
| SpatialGym | `SpatialGym` | `vision` | dataset download, extra requirements | no |

Names map to classes in `vagen/configs/env_registry.yaml`. PrimitiveSkill and Navigation run
in a separate server process that the [RemoteEnv](#remoteenv) client talks to. Install the
prerequisites first:

=== "PrimitiveSkill"

    ```bash
    pip install "mani_skill<=3.0.0b22" gymnasium "numpy<=2.2"
    python -m mani_skill.utils.download_asset partnet_mobility_cabinet
    python -m mani_skill.utils.download_asset ycb
    python -m vagen.envs.primitive_skill.serve   # serves on :8000
    ```

=== "Navigation"

    ```bash
    pip install ai2thor   # needs a GPU with cloud rendering; may need libvulkan1
    python -m vagen.envs.navigation.pre_download_scenes
    python -m vagen.envs.navigation.serve        # serves on :8000
    ```

=== "SpatialGym"

    ```bash
    hf download yw12356/spatial_gym_dataset --repo-type dataset \
      --local-dir vagen/envs/spatial_gym/room_data
    pip install -r vagen/envs/spatial_gym/requirements.txt
    ```

Server options (`--devices`, `--port`, `--max_envs` or `--max_envs_per_gpu`) are in
`vagen/envs/primitive_skill/README.md` and `vagen/envs/navigation/README.md`.

## Prompt formats

`prompt_format` in `envs[].config` selects the response the model is asked for and how it is
parsed.

| Format | Response shape |
|---|---|
| `wm` | `<perception>...</perception><reasoning>...</reasoning><prediction>...</prediction><answer>...</answer>` |
| `wm_think` | Optional native `<think>...</think>` prefix, then the full `wm` response |
| `free_think` | `<think>...</think><answer>...</answer>`; the opening `<think>` may come from the chat template |
| `answer` | Optional free text or closed thinking, then one `<answer>...</answer>` at the end |
| `no_think` | Exactly one `<answer>...</answer>` and nothing else |
| `eval_mode` | Like `answer`: lenient text before one final `<answer>...</answer>` |

| Env | Formats | Default |
|---|---|---|
| sokoban | `wm`, `wm_think`, `free_think`, `answer` | `wm` |
| frozenlake | `wm`, `free_think` | `free_think` |
| primitive_skill | `wm`, `free_think` | `wm` |
| navigation | `wm`, `free_think`, `no_think`, `eval_mode` | `free_think` |

SpatialGym has no `prompt_format` key: `prompt_config.enable_think: true` (default) uses
`free_think`, `false` uses answer-only parsing. For native-thinking models use `wm_think` or
`free_think` ([Models](../guides/models.md#native-thinking-models)).
[State reward](../guides/state-reward.md) requires `wm` or `wm_think`.

## Response-format rules

A turn is well-formed (`format_correct`) only when:

- The whole response, apart from surrounding whitespace, matches the format, sections in order.
- Each section appears once and contains no other section's tag.
- `<answer>` holds 1 to `max_actions_per_step` actions separated by `action_sep`; a longer
  list is malformed, not truncated.

Text inside a closed `<think>...</think>` is never executed or scored; only sections after the
last `</think>` count.

A malformed turn earns no format or state reward. Whether an action salvaged from its text
still executes depends on the environment: Sokoban and FrozenLake discard it under
`strict_format: true` (the default) and execute it under `false`; Navigation never executes
it; PrimitiveSkill and SpatialGym always do. On Sokoban `free_think` and SpatialGym, the
salvaged action may come from GLM's native `<|begin_of_box|>...<|end_of_box|>` answer.

## Common `config` keys

| Key | Sokoban | FrozenLake | PrimitiveSkill | Navigation | SpatialGym | Description |
|---|---|---|---|---|---|---|
| `render_mode` | `text` | `text` | `vision` | n/a | `vision` | `text` or `vision`. |
| `format_reward` | `0.1` | `0.02` | `0.1` | `0.0` | `0.0` | Paid on a well-formed turn with a valid action. Navigation: an end-of-episode bonus on success if every turn was well-formed. |
| `success_reward` | `1.0` | `1.0` | `10.0` | `1.0` | n/a | Paid on task success. |
| `strict_format` | `true` | `true` | n/a | n/a | n/a | Discard actions salvaged from a malformed turn. |
| `max_actions_per_step` | `3` | `5` | `2` | `5` | n/a | Actions allowed in one `<answer>`. |
| `action_sep` | `,` | `,` | <code>&#124;</code> | <code>&#124;</code> | n/a | Separator between actions. |
| `use_example_in_sys_prompt` | `true` | `true` | n/a | n/a | n/a | Include a worked example in the system prompt. |
| `image_placeholder` | `<image>` | `<image>` | `<image>` | `<image>` | `<image>` | Image token in vision observations. |

## Sokoban

Actions `Up`, `Down`, `Left`, `Right`. Source: `vagen/envs/sokoban/sokoban_env.py`.

| Key | Default | Description |
|---|---|---|
| `dim_room` | `[6, 6]` | Room height and width. |
| `num_boxes` | `1` | Boxes per room. |
| `max_steps` | `100` | Primitive moves before the game ends. Episode length is `max_turns`. |
| `min_solution_steps` | `null` | `[min, max]` shortest-solution length; reset retries until a room fits. |
| `map_partition` | `null` | `train`, `eval` or `null`; holds out room layouts (see below). |
| `prompt_examples` | `null` | Example set for `wm`/`wm_think`: `current` or `balanced`. |

`map_partition` hashes each generated layout into `map_partition_modulus` (default `4`)
buckets: `eval` accepts only bucket `map_partition_eval_bucket` (default `0`), `train` every
other bucket. Shipped train splits use `map_partition: train` with seeds `[1, 10000, 1]`; dev
and test splits use `eval` with disjoint seeds. `examples/train/sokoban/seeds.yaml` holds 256
fixed test seeds already solvable in 1-5 steps; reference them from a YAML in that directory with `seed_list: seeds.yaml:test`.

## FrozenLake

Actions `Left`, `Down`, `Right`, `Up`. Source: `vagen/envs/frozenlake/frozenlake_env.py`.
Set `prompt_format: wm` explicitly for state reward.

| Key | Default | Description |
|---|---|---|
| `size` | `4` | Grid is `size` by `size`. |
| `p` | `0.8` | Probability a generated tile is frozen rather than a hole. |
| `desc` | `null` | Fixed map as a list of strings; `null` generates one per seed. |
| `is_slippery` | `false` | Gym's slippery dynamics (and the matching system-prompt rule). |
| `slip_prob` | `0.0` | Extra VAGEN slip: with this probability a move goes perpendicular. Applied independently of `is_slippery`. |

## PrimitiveSkill

ManiSkill tabletop manipulation with `pick`, `place` and `push` primitives, through
`name: RemoteEnv`. Source: `vagen/envs/primitive_skill/primitive_skill_env.py`.

| Key | Default | Description |
|---|---|---|
| `env_id` | `AlignTwoCube` | Task: `AlignTwoCube`, `PlaceTwoCube`, `StackThreeCube` or `PutAppleInDrawer`. |

## Navigation

AI2-THOR instruction following from egocentric images, through `name: RemoteEnv`. Source:
`vagen/envs/navigation/navigation_env.py`.

| Key | Default | Description |
|---|---|---|
| `eval_set` | `base` | `base`, `common_sense`, `complex_instruction`, `visual_appearance`, `long_horizon`, or `base_train`, `common_sense_train`, `long_horizon_train`. The seed indexes tasks modulo the set size. |
| `per_turn_format_reward` | `0.01` | Per well-formed turn that executes an action. |
| `max_steps` | `30` | Primitive moves before the episode ends. |
| `success_threshold` | `1.0` | Distance (meters) that counts as reaching the goal. |
| `resolution`, `fov` | `255`, `100` | Frame size in pixels and camera field of view. |
| `multiview` | `false` | Add a top-down map camera to each observation. |
| `step_length` | `0.3` | Meters per move. |
| `example_count` | `0` | Worked examples in the system prompt. |

## SpatialGym

Spatial reasoning over rooms from the Theory of Space framework. Source:
`vagen/envs/spatial_gym/env_config.py`. The seed indexes a downloaded run
(`run{seed:02d}` under `data_dir`), so the seed range cannot exceed the runs you downloaded.

| Key | Default | Description |
|---|---|---|
| `exp_type` | `passive` | `passive` or `active`. |
| `max_exp_steps` | `20` | Exploration turns; keep `max_turns` at least one higher. |
| `data_dir` | `vagen/envs/spatial_gym/room_data/` | Dataset root; a relative path resolves against the VAGEN checkout, e.g. `vagen/envs/spatial_gym/room_data/1-room`. |
| `eval_tasks` | `[{task_type: rot, task_kwargs: {}}]` | Questions asked after exploration; valid `task_type` values are the short names in `vagen/envs/spatial_gym/evaluation/task_types.py`. |
| `prompt_config.enable_think` | `true` | `free_think` when true, answer-only when false. |

## RemoteEnv

`RemoteEnv` is the client for any environment served over HTTP. It reads the keys below and
forwards every other `config` key to the server-side environment.

| Key | Default | Description |
|---|---|---|
| `base_urls` | none | Server URL, or a list of URLs. Required unless `url_file` is set. |
| `url_file` | none | File with one URL per line. |
| `timeout` | `120.0` | Request timeout in seconds. |
| `retries`, `backoff` | `6`, `2.0` | Retries per request and backoff multiplier. |
| `failover_after_failures` | `4` | Switch to the next URL after this many failures. |
| `token` | none | API key sent to the server. |

To serve your own environment this way, see [Custom environment](../customize/environment.md).
