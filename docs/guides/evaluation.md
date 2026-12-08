# Evaluation

Evaluation runs the same harness-owned episode loop as training against an
OpenAI-compatible endpoint: a model you serve locally with SGLang or vLLM, or a hosted
model on OpenRouter. With matching configs, an evaluation score is comparable to the
training validation score on the same seeds.

Each environment has a `config.yaml` and launchers under `examples/evaluate/<env>/`.
Navigation and PrimitiveSkill also need a running environment server, and SpatialGym its
dataset; see [Environments](../reference/environments.md).

## Evaluate a pretrained or hosted model

=== "SGLang"

    ```bash
    MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
      bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh
    ```

=== "vLLM"

    ```bash
    MODEL_PATH=Qwen/Qwen2.5-VL-3B-Instruct \
      bash examples/evaluate/sokoban/vllm/eval_qwen25_vl_3b.sh
    ```

=== "OpenRouter"

    ```bash
    export OPENROUTER_API_KEY=...
    bash examples/evaluate/sokoban/run_eval.sh examples/evaluate/sokoban/config.yaml \
      backends.openrouter.model=anthropic/claude-sonnet-4.5
    ```

The local launchers start the server, wait until it answers, run
`python3 -m vagen.evaluation`, and stop the server on exit. They read `MODEL_PATH`, `PORT`,
`TP`, `MEM_FRACTION` and `MAX_MODEL_LEN` (plus `DP` for SGLang, `MAX_IMAGES` for vLLM); the
server log goes to `$SERVER_LOG` (default `/tmp/vagen_server_<PORT>.log`). Extra arguments
are OmegaConf overrides of the config, e.g. `run.max_concurrent_jobs=16`.

Every endpoint, including a local server, is configured through the OpenAI-compatible
`backends.openrouter` block: the launchers point its `base_url` at the local server. To
evaluate another API (Azure OpenAI, Anthropic, Gemini), run a proxy such as LiteLLM and set
`backends.openrouter.base_url` (and `api_key`) to it.

For a native-thinking model, enable thinking per request and, on vLLM, give the server its
reasoning delimiters ([why](models.md#native-thinking-models)):

```bash
VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
  MODEL_PATH=Qwen/Qwen3.5-4B \
  bash examples/evaluate/sokoban/vllm/eval_qwen25_vl_3b.sh \
  envs.0.config.prompt_format=wm_think \
  envs.0.chat_config.extra_body.chat_template_kwargs.enable_thinking=true \
  envs.0.chat_config.extra_body.thinking_token_budget=128
```

## Evaluate a trained checkpoint

With the default `save_contents`, each checkpoint includes a Hugging Face model at
`global_step_<N>/actor/huggingface`; the best-validating actor is at
`best_actor/huggingface` ([Best actor](training.md#best-actor)). Pass either as `MODEL_PATH`:

```bash
CKPT=$PWD/exps/vagen_experiments/sokoban_default_gae_qwen25vl3b/verl_checkpoints
MODEL_PATH=$CKPT/global_step_200/actor/huggingface \
  bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh
```

If you trained without `hf_model` in `save_contents`, merge the FSDP shards first with
`python -m verl.model_merger`.

Shipped configs end `experiment.dump_dir` in `${model_name:${backends.openrouter.model}}`,
which turns a checkpoint path into `<experiment>-global_step_<N>` (or
`<experiment>-best_actor`) and a Hub id into `Qwen_Qwen2.5-VL-3B-Instruct`. Keep this suffix
in your own configs, or two checkpoints share one `summary.json`.

## Compare context policies

The context policy is a per-environment key, so an ablation is one override:

```bash
for H in concat no_concat; do
  bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh \
      "envs.0.harness=$H" "envs.0.tag_id=sokoban_$H"
done
bash examples/evaluate/sokoban/sglang/eval_qwen25_vl_3b.sh \
    envs.0.harness=compact envs.0.compact_budget=1200 envs.0.tag_id=sokoban_compact
```

`compact` refuses to start without `compact_budget` or `max_response_length`. `1200`
matches the compact training script; a budget that holds a whole episode never compacts.
Give each run its own `tag_id`: results resume on `(env, seed, tag_id, model)`, so runs
sharing a tag skip each other's episodes.
`envs.0.harness` also accepts a `module:Class` path (see
[Custom harness](../customize/harness.md)); the policies are explained in
[Context policies](../concepts/context-policies.md).

## Output

Results go to `experiment.dump_dir`, under the config's top-level `fileroot`. A relative
`fileroot` resolves against the config file's directory (`examples/evaluate/<env>/eval_runs/`
by default); set `VAGEN_EVAL_ROOT` to an absolute path to put them elsewhere.

```text
<fileroot>/rollouts/eval_sokoban/<model name>/
└── tag_<tag_id>/
    ├── summary.json                 # aggregate metrics + per-episode records
    └── <YYYYmmdd-HHMMSS>-<uuid8>/   # one episode
        ├── metrics.json             # success, cumulative_reward, finish_reason, model
        └── sft.json, transcript.txt, raw_responses.json, assistant_texts.json, images/
```

`summary.json` holds `n_episodes`, `success_rate`, `avg_cumulative_reward`, `avg_turns`,
`error_rollouts`, an `episodes` list, and a `per_tag` breakdown. `sft.json` is one
LLaMA-Factory ShareGPT sample per conversation.

Completed episodes end with `finish_reason` `done`, `max_turns` or `no_room`. Failures
(`empty_generation`, `env_error`, `setup_error`, `error`) are listed in `error_rollouts`,
count as failures in `success_rate`, and rerun on resume. If every episode fails (e.g. a
wrong `api_key`, model id or `base_url`), the command exits non-zero instead of writing a
score.

## Resuming

To finish an interrupted evaluation, rerun the same command. `run.resume` controls what
happens to an existing `dump_dir`:

- `skip_completed` (default): delete this run's failed rollouts, then skip every episode the
  same model already completed, keyed on `(env, seed, tag_id, model)`.
- `force_rerun`: delete this run's tags and run everything again.
- `off`: run everything and keep existing rollouts.

The full config schema (`envs[]` keys, `chat_config`, backends) is in
[`vagen/evaluation/README.md`](https://github.com/mll-lab-nu/VAGEN/blob/main/vagen/evaluation/README.md).
