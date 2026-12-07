# Configuration

A run is assembled from three places, and knowing which is which saves most of the
confusion:

| | what it sets | where |
|---|---|---|
| **The training script** | the experiment's hyperparameters, written out in full — model, estimator, batch sizes, budgets, seeds — as hydra overrides | `examples/train/<env>/*.sh` |
| **The dataset yaml** | which environments, how many, how many turns, per-turn budgets | `data.train_files` / `data.val_files` |
| **The base config** | everything shared, with defaults: SGLang rollout, offloading, micro-batching, the VAGEN agent loop, experiment directory | [`vagen/configs/vagen_multiturn.yaml`](https://github.com/mll-lab-nu/VAGEN/blob/main/vagen/configs/vagen_multiturn.yaml) |

A script is a block of user-adjustable variables followed by one
`python3 -m vagen.training.main ...` call; arguments appended on the command line come last
and win. `python3 -m vagen.training.main` loads `vagen_multiturn.yaml` by itself and finds
verl's configs as the installed `verl` package, so no script sets a config path,
`PYTHONPATH` or a verl checkout. Relative data yamls and the experiment directory
(`exps/<project_name>/<experiment_name>` by default) are resolved against the VAGEN
checkout, so a script runs from any directory.

| shared knob | default | meaning |
|---|---|---|
| `seed` | `1` | one seed for data order, rollout sampling and FSDP init |
| `full_determinism` | `True` | bit-reproducible rollouts and training; pass `full_determinism=False` with `trainer.use_v1=True` |
| `trainer.experiment_dir` | `exps/${trainer.project_name}/${trainer.experiment_name}` | checkpoints, rollout and validation dumps |
| `data.env_overrides` | — | deep-merged into every env spec's `config`, train and val: `+data.env_overrides.state_reward.scorer=exact` |
| `data.train_env_overrides` | — | the same, training data only (training-only shaping such as `state_reward.prediction_scoring`) |

---

## Context policy — `trainer.harness`

The central choice. An episode is many turns; a training row is one conversation. The
harness decides how the first maps onto the second.

| `harness` | one episode becomes | use when |
|---|---|---|
| `concat` | **one** row holding every turn | the default; the episode fits the response region |
| `no_concat` | **one row per turn**, each a fresh conversation | history is not needed, or will not fit |
| `compact` | a row per conversation, summarised and reopened when full | long episodes that must keep context |

`compact` is closely related to **CompactionRL** ([arXiv:2607.05378](https://arxiv.org/abs/2607.05378),
Li et al., 2026), which trains task execution and summary generation jointly under context
compaction. Here the summary is produced by the policy and trained with everything else, so
the same comparison applies.

```yaml
trainer:
  harness: compact
  compact_budget: 1200          # compact only: the conversation size that triggers a summary.
                                # ★ Size it against max_turns -- see the tip below. The
                                # shipped default is 4000, which at sokoban's max_turns: 5
                                # holds a whole episode and so never fires. 1200 is what
                                # train_default_gae_compact_qwen25vl3b.sh uses.
  compact_summary_budget: null  # null -> max(1, min(response_length_per_turn, compact_budget // 4))
```

!!! danger "`harness` and `algorithm.adv_estimator` are one choice"
    `no_concat` and `compact` split an episode across rows, so a per-row estimator scores a
    fraction of an episode as though it were the whole thing. The trainer **refuses** the
    combination at startup rather than training on it:

    ```
    ValueError: algorithm.adv_estimator=... scores one row at a time, but
    trainer.harness=... splits an episode across rows
    ```

    Use a trajectory estimator with those two — see the table below.

!!! tip "`compact_budget` has to be sized against `max_turns`"
    Compaction fires only if a whole episode does **not** fit in one conversation. At
    sokoban's `max_turns: 5` a budget of 2100 holds the entire episode, nothing is ever
    summarised, and the arm silently reports `concat`'s numbers under another name. 1200
    buys about three turns and then two.

### Adding your own

`harness` is not a closed set. Either register a `BaseHarness` subclass, or give an import
path and register nothing:

```python
from vagen.harness import BaseHarness, register_harness

@register_harness("mine")
class MyHarness(BaseHarness): ...
```

```yaml
# training
trainer:
  harness: mine    # a registered name; needs the module imported in every worker, below
```

```yaml
# evaluation -- examples/evaluate/<env>/config.yaml
envs:
  - name: Sokoban
    harness: mypkg.harnesses:MyHarness   # an import path
```

(Only one `harness` key per block. Writing it twice under the same `trainer:` is a duplicate
mapping key, and OmegaConf raises an error.)

In training, verl builds a separate registry in each worker process, so your module has to
be imported inside every one of them. That is what `actor_rollout_ref.model.external_lib`
does.

★ In evaluation, use the import path. `run_eval` never imports anything on your behalf —
there is no `external_lib` setting there — so a registered name on its own fails with:

```
unknown harness 'mine'; choose from ['compact', 'concat', 'no_concat']
```

The harness implementation is an ordinary async loop:

```python
async def run_episode(self, client, env):
    observation, _ = await env.reset()
    messages = [await env.system_prompt(), observation]
    while True:
        response = await client.create(messages)
        observation, reward, terminated, truncated, info = await env.step(response)
        if terminated or truncated:
            return
```

`client.create` owns message-to-conversation routing and token recording. The scoring seam
owns reward attribution. Training and evaluation therefore execute the same harness code.

## Model family — `trainer.model_adapter`

```yaml
trainer:
  model_adapter: auto
```

This selects chat-template and multimodal rendering under `vagen/models/<family>/`.
`auto` detects the shipped Qwen, InternVL, and GLM families from the processor class;
the family name can be set explicitly when using a custom wrapper.

| value | supported checkpoints |
|---|---|
| `qwen` | Qwen2.5-VL, Qwen3-VL, Qwen3.5 and text Qwen variants |
| `internvl` | InternVL3 and InternVL3.5 Hugging Face checkpoints |
| `glm` | GLM-4.6V checkpoints |
It is independent of the inference transport: training still uses VERL, while evaluation
uses a configured `EvaluationBackend`.

---

## Advantage estimator — `algorithm.adv_estimator`

VAGEN overrides verl's default `gae` with `default_gae`. verl's own estimators open every
row with `nextvalues=0`, which is right only when the row ends in a true terminal state and
wrong when it is merely one turn of a longer trajectory.

| estimator | scores | extra parameter |
|---|---|---|
| `default_gae` | the trajectory, rows stitched back together — **the default** | — |
| `turn_level_gae` | per turn | — |
| `token_level_gae` | per token, across the trajectory | — |
| `trajectory_grpo` | group-relative, over trajectories | — |
| verl's `gae`, `grpo`, … | one row — **`concat` only** | — |

!!! danger "One more startup refusal"
    All but `trajectory_grpo` need a critic and refuse without `critic.enable=True` — a
    `ValueError` at startup, the same class of trap as the harness rule above.

    An estimator may also declare `undiscounted=True` at registration, which refuses the
    run unless `algorithm.gamma=1.0`. None of the shipped estimators does; it is there for
    a custom one that mixes a per-token and a per-turn clock, where the two only agree at
    1.0 and the disagreement otherwise looks like noise rather than a bug.

!!! warning "Timeout truncation is not yet value-bootstrapped"
    `TurnLimit` distinguishes an environment termination from a `max_turns` truncation,
    but the final observation value is not yet carried into the training batch. Both GAE
    implementations therefore currently start their backward recursion from zero at either
    kind of episode boundary. Do not describe a time-limit cutoff as theoretically terminal
    when interpreting returns; proper truncation bootstrapping remains follow-up work.

---

## The dataset yaml

One entry per environment family. `examples/train/sokoban/train_sokoban_vision.yaml` is the
worked example.

```yaml
envs:
  - name: Sokoban          # a key in vagen/configs/env_registry.yaml
    n_envs: 10000          # how many instances to materialise
    data_source: sokoban   # a label, for logging
    seed: [1, 10000, 1]
    max_turns: 5
    response_length_per_turn: 512
    max_env_response_per_turn: 256
    config: {}             # environment settings; shared wrappers are handled first
```

| key | meaning |
|---|---|
| `name` | registered environment name |
| `tag_id` | **required in an eval config.** Names the results directory (`tag_<id>`) and is part of the resume key, so two env entries in one run must not share one |
| `n_envs` | number of instances |
| `data_source` | label only |
| `seed` | see **Seeds** |
| `seed_list` | explicit seeds, at least `n_envs` of them; overrides `seed`. A string `seeds.yaml:test` reads list `test` from a yaml beside this one (training data only) |
| `max_turns` | environment steps per episode. A **cap**, not an expectation |
| `response_length_per_turn` | hard cap on one generation — it becomes `max_tokens` |
| `max_env_response_per_turn` | ceiling on one observation; over it the text is cut. Default 2048 |
| `thinking_token_budget` | tokens allowed *inside* a reasoning block — see **Budgets** |
| `env_response_length` | deprecated spelling of `max_env_response_per_turn`; setting both raises |
| `config` | environment-specific settings. `state_reward` is removed to build its shared wrapper; remaining keys initialize the environment config dataclass |

### Seeds

One of these three forms (not a block to paste — each line is a whole alternative):

```text
seed: [7]                # 1 element: a base seed; actual seeds are sampled from [0, 2**31-1]
seed: [0, 99]            # 2 elements: sampled from the INCLUSIVE range, with repeats
seed: [0, 99, 1]         # 3 elements: as above, each value used at most `limit` times
```

!!! warning "The third element is an occurrence limit, not a step, and the range is inclusive"
    With `limit: 1` the loader draws `n_envs` values from `range(min, max+1)` **without**
    replacement. So `n_envs` must equal `max - min + 1`, or one value is dropped — the
    *same* one on every run at a fixed `data.base_seed`, since the RNG is seeded from it — and where an environment indexes its dataset as
    `seed % len(dataset)`, the surplus wraps onto item 0 and scores it twice.
    `tests/test_eval_matches_val.py` checks this for the shipped eval configs.

Training and evaluation derive seeds identically, so one directive gives the same seeds on
both sides. The global offset is `data.base_seed`, which is **not** in verl's data schema
and so needs the `+` prefix on the command line:

```bash
+data.base_seed=1234
```

Without the `+`, hydra rejects it: `Could not override 'data.base_seed'`.

### Budgets

Two independent caps that do different things:

- **`response_length_per_turn`** becomes `max_tokens`. A guillotine: the model is never told
  about it, so it plans as if unbounded and is cut wherever it happens to be.
- **`thinking_token_budget`** makes the engine *force the closing tag* when a reasoning
  block runs long, so the turn is bounded rather than truncated and still produces an
  answer.
- **`stop_strings`** ends a turn at an environment protocol boundary while retaining the
  delimiter in the sampled response. For example, InternVL Sokoban uses
  `stop_strings: ["</answer>"]` so post-answer rambling does not consume the rest of the
  per-turn budget.

The second needs the engine to know where a reasoning block begins and ends. That is
per-model, so it lives in the training script rather than here:

```bash
+actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_start_str="'<think>'" \
+actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_end_str="'</think>'" \
+actor_rollout_ref.rollout.engine_kwargs.sglang.reasoning_parser=qwen3 \
+actor_rollout_ref.rollout.engine_kwargs.sglang.enable_strict_thinking=True
```

Only the selected backend consumes its block. vLLM refuses the request without the
delimiters; SGLang needs its parser and strict-thinking grammar to enforce the translated
budget. The nested quoting is required because Hydra rejects a bare `<think>`.

!!! note "A thinking budget bounds the block, not the response"
    Measured on Qwen3.5-4B, `thinking_token_budget: 512` closes the block at exactly 511
    tokens — but the model often carries on in the visible content. It buys a well-formed,
    scoreable turn; it does not buy brevity.

---

## Per-environment `config:`

Most keys are passed to the environment's config dataclass, so they differ per environment
— **and so do the defaults for keys they share.** `state_reward` is the shared exception:
VAGEN removes it first and builds `StateRewardWrapper`; `max_turns` lives outside this block
and builds `TurnLimit`. Sokoban
(`vagen/envs/sokoban/sokoban_env.py`):

| key | default | notes |
|---|---|---|
| `render_mode` | `text` | `text` or `vision` |
| `prompt_format` | **`wm`** | see below |
| `format_reward` | **`0.1`** | ordinary shipped yamls set `0.02`; the Sokoban state-reward recipe sets `0.03` |
| `success_reward` | `1.0` | |
| `strict_format` | `true` | a malformed turn has its actions discarded |
| `use_example_in_sys_prompt` | `true` | |
| `max_actions_per_step`, `action_sep`, `dim_room`, `num_boxes`, `max_steps`, `min_solution_steps` | | |

FrozenLake's defaults are **not** the same — `prompt_format` defaults to `free_think` and
`format_reward` to `0.02` (`strict_format` is `true` in both). Read the dataclass for the environment you are configuring.

### `prompt_format`

| format | shape | available on |
|---|---|---|
| `wm` | `<perception><reasoning><prediction><answer>` | sokoban, frozenlake, primitive_skill, navigation |
| `wm_think` | optional native `<think>...</think>` prefix, then canonical `wm` | **sokoban only** |
| `free_think` | `<think>...</think><answer>...</answer>`; a chat template may supply the opening think tag | sokoban, frozenlake, primitive_skill, navigation |
| `answer` | `<answer>` only | **sokoban only** |
| `no_think`, `eval_mode` | strict or lenient answer-only output | **navigation only** |

`free_wm` remains a compatibility alias for Sokoban's `wm_think`, but new configs should
not use it. `SpatialGym` has no `prompt_format`: `prompt_config.enable_think` selects
`free_think` or answer-only parsing.

!!! danger "Thinking delimiters are model-family specific"
    Qwen3-VL, Qwen3.5 and GLM may have the chat template open the reasoning channel before
    generation. `wm_think` and `free_think` therefore accept a response whose first
    delimiter is `</think>`; neither requires the model to generate a second opening tag.

    GLM's native `<|begin_of_box|>…<|end_of_box|>` answer can be salvaged for action
    execution, but it is not canonical and receives no format reward. VAGEN never rewrites
    sampled token IDs or rollout logprobs into `<answer>`.

### Model-family compatibility

The shared training defaults enable fused kernels, but some model launchers need
family-specific exceptions:

- **InternVL3.5:** set `actor_rollout_ref.model.use_fused_kernels=False`; the generic fused
  path is text-only for an unknown VLM. With SGLang 0.5.13, the pinned `verl` shim loads
  the full processor and safely re-expands pre-tokenized image placeholders. Keep the
  launcher's `qwen3` reasoning parser and strict-thinking mode. Also keep
  `engine_kwargs.vllm.hf_overrides.tie_word_embeddings=false` when explicitly using vLLM,
  so it loads the checkpoint's separate language-model head.
- **GLM-4.6V-Flash:** keep native thinking enabled, raw rollout logprobs enabled, and the
  GPT-J-style multimodal RoPE compatibility hook used by its launcher.

The shipped launchers select SGLang by default. Before a long run, use the exact launcher and append
`trainer.val_only=true trainer.save_freq=-1 trainer.test_freq=-1` to validate prompt,
parser, vision inputs and harness together.

---

## State reward

An optional extra reward for what the agent *says* about the world, alongside what it does.
A judge model reads the `<perception>` and `<prediction>` sections, turns them into
structured relations, and compares those with the environment's real state. Off by default.

★ It is configured under **`envs[].config.state_reward`**, not under `trainer`. Training and
evaluation both construct the environment from that block, so the same reward definition
applies in both paths. The old `trainer.state_reward` location is deleted, with no fallback.

There are two halves to it:

1. **The per-environment settings**, under `envs[].config.state_reward`: which sections to
   score, the absolute reward for one perfect section on one turn, and the judge endpoint.
2. **The environment's own spec**, a `STATE_REWARD_SPEC` attribute on the environment class.
   This is what reads the true state and phrases the question for the judge, so it has to be
   written per environment. Sokoban's is
   [`vagen/envs/sokoban/state_reward_spec.py`](https://github.com/mll-lab-nu/VAGEN/blob/main/vagen/envs/sokoban/state_reward_spec.py),
   set on the class in `sokoban_env.py`. Turning the reward on for an environment that has
   no spec raises an error rather than quietly scoring zero.

Sokoban already ships a spec. A complete working example is
[`examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh`](https://github.com/mll-lab-nu/VAGEN/blob/main/examples/train/sokoban/train_default_gae_sr_qwen25vl3b.sh)
— the `sr` in the name. It sources `scripts/start_judge.sh`, which starts the judge, waits for
`/health`, and reaps it on exit; its train/validation yaml files contain:

```yaml
envs:
  - name: Sokoban
    config:
      state_reward:
        state_estimation:      {enable: true, reward: 0.03}
        transition_prediction: {enable: true, reward: 0.03}
        score_base: 0.334
        judge_base_url: http://127.0.0.1:8123/v1
        judge_model: Qwen/Qwen3-4B-Instruct-2507
```

Before spending GPU time on it, check the judge can actually do the conversion on your
environment: `JUDGE_URL=http://127.0.0.1:8123 python tools/judge_eval.py` scores it
against hand-labelled cases. A judge that reads the descriptions wrong pays a reward
signal that looks like learning.

A launcher changes any of these without its own yaml copy through `data.env_overrides`.
[`train_bi_level_gae_sr_qwen25vl3b.sh`](https://github.com/mll-lab-nu/VAGEN/blob/main/examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh)
scores exactly against the true layout, so it needs no judge:

```bash
+data.env_overrides.state_reward.scorer=exact \
+data.env_overrides.state_reward.score_base=0.432 \
+data.train_env_overrides.state_reward.prediction_scoring=change \
```

To run the bi-level SR scripts (sokoban and frozenlake) with a judge instead, follow the
header comment of the script: add `source "$(dirname "$0")/../../../scripts/start_judge.sh"`
above the python call, change `scorer=exact` to `scorer=judge`, and lower
`actor_rollout_ref.rollout.gpu_memory_utilization` from 0.6 to 0.5 so the judge (TP4,
about 14 GB) and the actor update fit on the same GPUs.

**`state_estimation`** scores the `<perception>`, i.e. the state the agent acted *from*.
**`transition_prediction`** scores the `<prediction>`, the state it acted *into*. They switch
on independently. Enabling either requires the complete canonical WM response; the switches
control which description receives judge supervision, not which fields exist.

**`reward` is absolute and per turn.** The Sokoban state-reward recipe uses `0.03` for
state estimation and `0.03` for transition prediction, with `score_base: 0.334` and an
environment `format_reward` of `0.03`. Across five turns, auxiliary and format shaping is
capped at `0.45`, while solving the task pays `1.0`.

**`score_base`** is subtracted from each description's F1 before it is paid, then the rest is
rescaled so a perfect description still earns the configured per-turn reward. It exists because scoring
about a third is free: naming any relation at all gets you there. Measured over 300 real
Sokoban starts, uniform random scores 0.334 and the best constant answer — "same, same",
which looks at nothing — scores 0.391. Set `0.0` to restore the old behaviour.

There is no state-reward `format_reward`. A malformed, legacy-tagged, reordered, or partial
turn earns no state reward; canonical formatting is the gate that makes descriptions
scoreable, not a separate line item. The environment's own `format_reward` remains the
single format knob.

There is also no `placement`. The environment pays each score on the final token of the span
that earned it, keeping reward production independent of the selected estimator.

---

## Asynchronous trainer

Training preserves the established V0 trainer by default. Append the single override
`trainer.use_v1=true full_determinism=False` to any launcher to select verl V1 `colocate_async`. The entrypoint
then enables TransferQueue, selects VAGEN's TQ agent-loop manager, and enables rollout
cache offload; those derived settings should not be toggled independently.

`trainer.v1.colocate_async.max_inflight_steps` (default `2`) bounds a training group's
span, `step - submitted_step + 1`. Running groups over it are cancelled and replaced as a
whole UID group; completed ones are held to it by lowering
`trainer.v1.sampler.max_off_policy_threshold` to the same value, and
`max_off_policy_strategy=wait` is refused while it is on. `0` disables it. Validation is
never cancelled.

See [Colocated asynchronous training](colocate-async.md) for the data boundary, failure
semantics, and switching contract.

---

## Logging and checkpoints

```yaml
trainer:
  val_before_train: true
  log_val_generations: 32
  val_log_select: balanced        # balanced | first | failures | successes | worst | best
  save_best_actor: true
  # best_actor_metric: reward        # <var> in <var>/mean@1; e.g. traj_success
  # best_actor_data_source: dev      # one source, or dev; unset = every non-test source (the dev split)
  # best_actor_mode: max             # max | min
  save_freq: 100                  # ★ set in vagen_multiturn.yaml; verl's own default is -1, never save
  max_actor_ckpt_to_keep: 1
  max_critic_ckpt_to_keep: 1
  rollout_data_dir: ${trainer.experiment_dir}/rollout_data      # per-step rollout dumps, as jsonl
  validation_data_dir: ${trainer.experiment_dir}/validation     # the same for validation
  replace_image_tokens_for_logging: true
  log_image: {enable: false, max_pending: 2, png_compress_level: 0}
```

!!! danger "`save_freq` comes from vagen_multiturn.yaml, not verl"
    verl's default is `-1` — never checkpoint. `vagen_multiturn.yaml` sets `100`; a launcher
    that loads verl's `ppo_trainer` directly instead trains for days and saves nothing.

!!! tip "Set `save_freq` against your wall clock"
    A requeued job resumes from the last checkpoint (`resume_mode: auto`), so `save_freq` is
    how much work a preemption costs. At 15 minutes a step against a 48-hour limit,
    `save_freq: 100` throws away up to 25 hours of it; `25` costs at most 6.

`save_best_actor` keeps the actor of the step with the best mean `<best_actor_metric>/mean@1`
over the selected data sources in `best_actor/`, beside the periodic checkpoints rather
than among them. A test split is never selected on. `max_actor_ckpt_to_keep` never prunes
it, a save that fails half-way leaves the previous one whole, and a resumed run
(`resume_mode: auto` or `resume_path`) reads the score to beat (`dev_score`) back from
`best_actor/best.json`. A changed metric, data source or mode starts a new bar. To select
on success rather than reward, which includes the format bonus:
`++trainer.best_actor_metric=traj_success`. Override all three keys with `++`: they are not
declared in the yaml (a bare key fails), and every shipped script already sets
`best_actor_data_source` (`+` fails on it).

`max_actor_ckpt_to_keep` / `max_critic_ckpt_to_keep` count the `global_step_*` checkpoints
on disk, not only the ones this process saved: a resumed run also prunes the ones written
before the resume. A step directory is removed once no role subdirectory remains.

---

## Filters

```yaml
filter:
  name: reward_variance_top_p
  filter_kwargs: {top_p: 0.9}
  enable: false
```

`filter_kwargs` is splatted into the registered function, so the accepted keys are that
function's. The two built in take **different** ones:

One of these two (each line is a whole alternative):

```text
filter: {name: reward_variance,       filter_kwargs: {topk: 0.2,  ddof: 0}, enable: true}
filter: {name: reward_variance_top_p, filter_kwargs: {top_p: 0.9, ddof: 0}, enable: true}
```

An unrecognised key is ignored in silence, so `topk` on `reward_variance_top_p` leaves it
at its default `top_p` of 0.9.

See [Custom Filter](custom-filter.md), [Custom Metric](custom-metric.md) and
[Known Issues](issues.md).
