# State reward

State reward pays the agent for what it *says* about the world, alongside what it does. It
scores the `<perception>` and `<prediction>` sections of a world-model (WM) response against
the environment's true state. It works on Sokoban, FrozenLake, or a custom environment that
declares a spec, and is off by default.

## What is scored

| Reward | Section | Compared against |
|---|---|---|
| `state_estimation` | `<perception>` | the state the agent acted *from* (before the step) |
| `transition_prediction` | `<prediction>` | the state the agent acted *into* (after the step) |

Each turn, VAGEN turns the section into relations such as `{object_id: box,
vertical_relation: below, horizontal_relation: same}` and computes an F1 against the true
relations, weighted by object type. It pays

```text
reward * max(0, (F1 - score_base) / (1 - score_base))
```

so a perfect description earns the full `reward` and a chance-level one earns nothing.

- **Format.** The environment must run `prompt_format: wm` (or `wm_think` for a
  native-thinking model), and the whole response must be well-formed: `<perception>`,
  `<reasoning>`, `<prediction>`, `<answer>`, in order, each once
  ([response-format rules](../reference/response-formats.md#response-format-rules)). A
  malformed turn earns no state reward. Only the final sections count; drafts inside a
  closed `<think>...</think>` are ignored.
- **Credit and metrics.** Each score lands on the last token of its section
  (`credit_site: section_end`); placement matters to per-token estimators such as
  `bi_level_gae`, while `default_gae` sums the episode's reward onto its last token. Validation reports per-episode totals as
  `state_estimation_reward` and `transition_prediction_reward` per data source.

## Configure it

State reward lives in each environment's config, `envs[].config.state_reward`, so training
and evaluation build the same reward. From `train_sokoban_vision_sr.yaml`:

```yaml
envs:
  - name: Sokoban
    max_turns: 5
    config:
      prompt_format: wm
      format_reward: 0.03
      state_reward:
        state_estimation: {enable: true, reward: 0.03}
        transition_prediction: {enable: true, reward: 0.03}
        score_base: 0.334
        scorer: judge
        judge_base_url: http://127.0.0.1:8123/v1
        judge_model: Qwen/Qwen3-4B-Instruct-2507
```

| Key | Default | Description |
|---|---|---|
| `state_estimation.enable` / `.reward` | `false` / `0.0` | Score `<perception>`; `reward` is the payment for a perfect turn. |
| `transition_prediction.enable` / `.reward` | `false` / `0.0` | Score `<prediction>`, same semantics. |
| `scorer` | `judge` | `judge` (an LLM parses the text) or `exact` (the env's closed-vocabulary parser; Sokoban and FrozenLake ship one). |
| `judge_base_url` / `judge_model` | none | OpenAI-compatible endpoint (including `/v1`) and model name. Required for `scorer: judge`. |
| `score_base` | `0.334` | F1 floor. `0.334` is the uniform-random floor; `0.432` sits just above the best constant description on Sokoban; `0` pays raw F1. |
| `aggregation` | `per_turn` | `episode_mean` pays mean turn quality times `max_turns`, so long failed episodes earn no more than short ones. Requires `max_turns`. |
| `prediction_scoring` | `state` | `change` scores only the relations the actions changed, minus what copying `<perception>` would score, clipped at 0. |
| `credit_site` | `section_end` | `turn_end` pays the combined score on the turn's last token. |

Enabling either reward on an environment whose `prompt_format` is set to anything other than
`wm`/`wm_think` fails when the environment is built. The check reads only the value you
write, so on FrozenLake, which defaults to `free_think`, always set `prompt_format: wm`;
otherwise every turn fails the WM parse and pays zero. The shipped `*_sr.yaml` files set it.

To change a key from a launcher, use `data.env_overrides` (merged into every env's
`config`, train and validation) or `data.train_env_overrides` (training only). Shipped
scripts already set some of these keys, so append with `++`:

```bash
++data.env_overrides.state_reward.scorer=exact \
++data.train_env_overrides.state_reward.prediction_scoring=change
```

## Score with an LLM judge

The judge recipe starts Qwen3-4B-Instruct-2507 on SGLang (TP 4, port 8123), waits for
`/health`, trains, and stops the judge on exit:

```bash
bash examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh
```

The script sources `scripts/start_judge.sh`, which reads `JUDGE_MODEL`, `JUDGE_PORT`,
`JUDGE_TP`, `JUDGE_MEM` and `JUDGE_LOG`. To reuse a judge you run yourself, on any host:

```bash
PORT=8123 TP=4 MEM=0.10 bash scripts/launch_judge.sh   # BACKEND=vllm for vLLM
START_JUDGE=0 JUDGE_URL=http://judge-host:8123 \
  bash examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh
```

`JUDGE_URL` has no `/v1`; the script appends it. The judge shares GPUs with rollout and the
actor update, so if the update runs out of memory, append
`actor_rollout_ref.rollout.gpu_memory_utilization=0.5` (VAGEN default `0.6`).

Before spending GPU time, check that the judge reads descriptions correctly. A judge that
misreads them pays a reward that looks like learning:

```bash
JUDGE_URL=http://127.0.0.1:8123 python tools/judge_eval.py
```

## Score exactly: the bi-level SR recipe

Sokoban and FrozenLake descriptions use a closed relation vocabulary, so `scorer: exact`
parses them with no judge. The bi-level SR recipes pair it with the `bi_level_gae`
estimator (see [Advantage estimators](../concepts/advantage-estimators.md)):

```bash
bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh
bash examples/train/frozenlake/train_bi_level_gae_sr_qwen25vl3b.sh
```

On top of the `*_sr.yaml` datasets they set `scorer=exact`, `score_base=0.432`,
`aggregation=episode_mean`, both rewards to `0.10`, and training-only
`prediction_scoring=change`, so validation still reports the `state` score. To use a judge
instead, follow the three steps in the script's header.

## Add state reward to a custom environment

An environment opts in by setting a `STATE_REWARD_SPEC` class attribute; inheriting
`HasStateReward` is optional. Enabling state reward on an environment without a spec fails
when the environment is built. Model yours on
[`vagen/envs/sokoban/state_reward_spec.py`](https://github.com/mll-lab-nu/VAGEN/blob/main/vagen/envs/sokoban/state_reward_spec.py):

```python
from vagen.envs import GymImageEnv, HasStateReward
from vagen.envs._common.rewards import StateRewardSpec
from vagen.envs._common.rewards.spatial import relation_judge_prompt, relative_relations


def relations(env):
    """True relations of each object to the player, right now."""
    return relative_relations(env.player_pos, (("key", env.key_positions),))


SPEC = StateRewardSpec(
    relations=relations,  # (1)!
    judge_prompt=relation_judge_prompt('"key". Any key -- "key1", "a key" -- is "key".'),  # (2)!
    object_weights={"key": 1.0},  # (3)!
)


class MyEnv(GymImageEnv, HasStateReward):
    STATE_REWARD_SPEC = SPEC
```

1. `env -> list[dict]` of true `{object_id, vertical_relation, horizontal_relation}` items,
   called before and after each step.
2. Prompt with a `{content}` placeholder asking the judge for those items as a JSON array.
3. Weight of each object type in the grouped F1.

Optional fields: `exact_parser` (`str -> list[dict]`, required for `scorer: exact`), and
`examples` / `axes` (example sections and vocabulary text appended to the system prompt when
the env's prompt lacks the WM tags). Your environment must also accept `prompt_format: wm`
and parse it with `parse_wm_sections` from `vagen/envs/_common/response_format.py`. See
[Custom environment](../customize/environment.md).
