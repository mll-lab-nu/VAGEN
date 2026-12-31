# Dataset YAML

A dataset YAML lists the environments a run trains or validates on. Point
`data.train_files` and `data.val_files` at one, or at a list:
`data.val_files="[test.yaml,dev.yaml]"` concatenates the files' entries. Each `envs[]` entry
expands into `n_envs` seeded environment instances.

## Example

`examples/train/sokoban/train_sokoban_vision.yaml`:

```yaml
envs:
  - name: Sokoban                 # key in vagen/configs/env_registry.yaml
    n_envs: 10000
    data_source: sokoban
    seed: [1, 10000, 1]           # every seed from 1 to 10000, once each
    max_turns: 5
    response_length_per_turn: 512
    max_env_response_per_turn: 256
    config:                       # see Built-in environments
      render_mode: vision
      format_reward: 0.02
      min_solution_steps: [1, 5]
      map_partition: train
      map_partition_modulus: 4
      map_partition_eval_bucket: 0
```

Put several entries in one file to train on a mixture; each keeps its own seeds, budgets and
`config`.

## `envs[]` keys

| Key | Default | Description |
|---|---|---|
| `name` | required | Registered environment name, e.g. `Sokoban`, `FrozenLake`, `SpatialGym`, `RemoteEnv`. |
| `n_envs` | required | Instances to create from this entry. |
| `data_source` | `default` | Logging label; metrics are grouped by it. A `_dev` or `_test` suffix logs validation under `dev/<name>/` or `test/<name>/`. |
| `seed` | `[0]` | Seed directive; see [Seeds](#seeds). |
| `seed_list` | `null` | Explicit seeds, overriding `seed`; the first `n_envs` are used. `<file>:<key>` (e.g. `seeds.yaml:test`) reads list `<key>` from a YAML in the same directory. |
| `max_turns` | `1` | Environment steps per episode, a cap. Set it explicitly: the default ends every episode after one step. |
| `response_length_per_turn` | `data.max_response_length` | One generation's `max_tokens`; clamped to `data.max_response_length`. |
| `max_env_response_per_turn` | `2048` | Ceiling on one observation, in tokens with images expanded; a longer observation's text is cut. |
| `thinking_token_budget` | `null` | Tokens allowed inside a native thinking block before the engine forces `</think>`. See [Models](../guides/models.md#per-turn-budgets). |
| `stop_strings` | `["</answer>"]` | Strings that end a turn; the match stays in the response. `[]` disables. |
| `config` | `{}` | Environment settings ([Built-in environments](../environments/index.md)); `state_reward` is read by VAGEN ([State reward](../guides/state-reward.md)). |

Any other key is an error. Evaluation configs use the same list with a few extra fields such
as `tag_id`; see [Evaluation](../guides/evaluation.md). To change `config` keys from the
command line, use `++data.env_overrides.<key>` ([Training configuration](configuration.md#core)).

## Seeds

A seed selects one environment instance: the same seed gives the same instance in training
and evaluation. Keep train, dev and test ranges disjoint.

| Form | Rule |
|---|---|
| `[base]` | `n_envs` seeds drawn from `[0, 2**31 - 1]`, values may repeat; `base` only keys the draw. |
| `[min, max]` | Uniform draws from `min..max` inclusive; values may repeat. |
| `[min, max, limit]` | Draws from `min..max` inclusive, each value at most `limit` times (not a step). Startup fails if `(max - min + 1) * limit < n_envs`. |

With `limit = 1` (i.e. `[min, max, 1]`), set `n_envs = max - min + 1` to use every value once; a smaller `n_envs`
draws a fixed random subset.

Draws are deterministic given the base seed, the entry's position in the file list, its
`name` and its directive, so reordering entries or `data.val_files` changes the drawn seeds;
`seed_list` is unaffected. The base seed is `++data.base_seed` (default `0`) in training and
`run.base_seed` in evaluation.

## Token budgets

A training row has a prompt region and a response region:

| Key | Default | Meaning |
|---|---|---|
| `data.max_prompt_length` | `1000` | Prompt region: system prompt plus first observation. |
| `data.max_response_length` | `4000` | Response region: under `concat`, every turn and every later observation. |
| `actor_rollout_ref.rollout.max_model_len` | engine default | Engine context limit. |

VAGEN checks these when the first episode starts:

- `response_length_per_turn` is clamped to `data.max_response_length`; above `max_model_len`
  it is an error.
- The system prompt plus first observation must fit `data.max_prompt_length`, or the episode
  errors; the opening is never truncated.
- A later observation over `max_env_response_per_turn` is truncated, with a one-time warning.
- Under `concat`, `max_turns * response_length_per_turn > data.max_response_length` logs a
  warning; later turns generate against the room left and overflow is truncated.

Size the `concat` response region for a full episode:
`max_turns * response_length_per_turn + (max_turns - 1) * observation_size <= data.max_response_length`,
and set `max_model_len` to at least the sum of both regions. For example, Sokoban vision with
5 turns of 512 tokens and 256-token frames needs `5 * 512 + 4 * 256 = 3584`, within the
default `4000`.

`no_concat` and `compact` split an episode across rows and budget differently; see
[Context policies](../concepts/context-policies.md).
