# Troubleshooting

Common problems, with the fix. Most startup errors print their own fix; this page covers the
ones that do not, and problems that raise no error at all. Search for a fragment of your
error message.

## Install

### `causal-conv1d` build fails

```text
error: failed to install trl==0.9.6 causal-conv1d==1.7.0 (set CUDA_HOME to a toolkit with nvcc if causal-conv1d built from source)
```

On hosts without access to GitHub release assets, the SGLang install cannot fetch the
prebuilt wheel and builds `causal-conv1d` from the PyPI source, which needs `nvcc`. The
installer looks under `/usr/local/cuda-<torch CUDA version>` and `/usr/local/cuda`; otherwise
set `CUDA_HOME` to a toolkit with `bin/nvcc`. If the build runs out of RAM, lower `MAX_JOBS`
(default `16`):

```bash
CUDA_HOME=/usr/local/cuda-13.0 MAX_JOBS=8 bash scripts/install.sh
```

### CUDA runtime not found

```text
libcudart.so.13 is not loadable: ...
```

The pinned Torch build targets CUDA 13. Install a CUDA 13 driver and runtime, or add the
directory containing `libcudart.so.13` to `LD_LIBRARY_PATH`.

## Startup errors

### Estimator needs a critic

```text
ValueError: algorithm.adv_estimator='default_gae' reads the critic's values, but no critic will be built.
```

verl builds a critic automatically only for the estimator name `gae`. Add
`critic.enable=True` for `default_gae`, `bi_level_gae` and `token_level_gae`.

### Unknown harness

```text
ValueError: unknown harness 'mine'; choose from ['compact', 'concat', 'no_concat'], or give an import path like 'mypkg.harnesses:MyHarness'.
```

A harness registered with `@register_harness` was never imported in the process that
resolves it. In training, add your module to `actor_rollout_ref.model.external_lib`; in
evaluation, pass the import path (`harness: mypkg.harnesses:MyHarness`). See
[Custom harness](../customize/harness.md).

### Separate reference policy not supported

```text
NotImplementedError: the V0 trainer does not support a separate reference policy (actor.use_kl_loss or algorithm.use_kl_in_reward without LoRA)
```

Keep `actor_rollout_ref.actor.use_kl_loss=False` and `algorithm.use_kl_in_reward=False`
(the defaults), or train with LoRA so the reference is the base model.

## Training

### Every compact rollout fails and the batch is empty

```text
CompactionMakesNoProgress: 2 conversations in a row closed after one turn.
RuntimeError: all 128 rollouts returned zero outputs, so there is nothing to train on.
```

`trainer.compact_budget` is too small to hold the system prompt, a summary and one
generation. Raise it; the shipped compact Sokoban script uses `1200` at `max_turns: 5`.

### A compact run behaves exactly like `concat`

Curves match a `concat` run, and the log line `[vagen] rollout -> rows: N rollouts produced
N rows` shows one row per rollout. A whole episode fits under `trainer.compact_budget`
(the default `4000` holds a full 5-turn Sokoban episode), so compaction never fires. Size it
below a full episode; see [Context policies](../concepts/context-policies.md#sizing-the-compaction-budgets).

### Row-level reward metrics look far too low under `no_concat` or `compact`

These policies produce several rows per episode, so per-row means such as
`critic/rewards/mean` and `critic/score/by_row/*` read `episode_reward / rows_per_episode`.
Read `critic/score/mean`, which VAGEN reports per episode, or
`custom_metrics/train/episode_score/mean`.

### No `best_actor/` directory appears

```text
[vagen] trainer.best_actor_metric='...' (data source dev) matches no validation metric (have e.g. [...]); no best actor is kept until one does
```

The metric or data source matches nothing validation logged; a `_test` source is refused.
Use a metric that validation logs (`reward`, `traj_success`; shown as `dev/<env>/...` in
W&B) and a dev source:
`++trainer.best_actor_data_source=dev` selects every source ending in `_dev`.

### A filter option has no effect

A filter ignores `filter_kwargs` keys it does not take, without an error.
`reward_variance` takes `topk`, `reward_variance_top_p` takes `top_p`, and both take `ddof`.
Only `top_p` is in the base config, so add the others with `+`:

```bash
filter.enable=true filter.name=reward_variance +filter.filter_kwargs.topk=0.2
```

See [Custom filter](../customize/filter.md).

### Vision environments train on stale images (SGLang)

SGLang's VLM embedding cache can return image features from before a weight sync. Every
shipped launcher disables it; add the same line to your own launchers:

```bash
export SGLANG_VLM_CACHE_SIZE_MB=${SGLANG_VLM_CACHE_SIZE_MB:-0}
```

### A tighter `thinking_token_budget` makes responses longer

The budget forces the closing `</think>`, but a native-thinking model often keeps reasoning
in the visible text afterwards: it bounds the think block, not the response. Also set
`response_length_per_turn`, and use `free_think` or `wm_think`, which ask for the answer
right after thinking. See [Per-turn budgets](../guides/models.md#per-turn-budgets).

### vLLM rejects `thinking_token_budget`

vLLM enforces a thinking budget only when `reasoning_config` delimiters are set. In training
pass `+actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.*`; in evaluation set
`VLLM_REASONING_CONFIG` before the eval launcher. The exact overrides are in
[Per-turn budgets](../guides/models.md#per-turn-budgets).

## Evaluation

### Two checkpoints overwrite one `summary.json`

`summary.json` is written per dump directory, and every verl checkpoint's basename is
`huggingface`. End `experiment.dump_dir` in `${model_name:${backends.openrouter.model}}`, as
every shipped eval config does (local servers also go through the `openrouter` backend); it
names the run and step.

### Results are not where you expected

A relative `fileroot` resolves against the eval config file's directory, not the working
directory, so results land in `examples/evaluate/<env>/eval_runs/` by default. Set
`VAGEN_EVAL_ROOT` to an absolute path.

## Hardware

### SGLang attention backend fails on B200 or RTX 6000 Pro

Select backends that support these GPUs:

```bash
+actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer \
+actor_rollout_ref.rollout.engine_kwargs.sglang.mm_attention_backend=triton_attn
```

### Out of memory, or fewer GPUs than the script asks for

Shipped scripts request 1 to 8 GPUs (`trainer.n_gpus_per_node`), and every GAE estimator
(`gae`, `default_gae`, `bi_level_gae`, `token_level_gae`) also trains a critic the size of the
actor. Lower GPUs and batch size together:

```bash
NGPUS_PER_NODE=2 bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh data.train_batch_size=64
```

### OOM when a state-reward judge shares the training GPUs

Lower the rollout engine's share (default `0.6`) so the judge and the actor update both fit:

```bash
actor_rollout_ref.rollout.gpu_memory_utilization=0.5
```

See [State reward](../guides/state-reward.md).
