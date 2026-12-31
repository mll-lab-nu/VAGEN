# Models

This guide covers swapping the policy model: the model adapter, the shipped launchers,
native-thinking models and their budgets, and the SGLang/vLLM reasoning flags. Start from
the shipped launcher for your model family and override from there.

## Model adapter

`trainer.model_adapter` selects how VAGEN renders chat templates and multimodal inputs. The
default, `auto`, detects `qwen`, `internvl` (`-hf` checkpoints) or `glm` from the processor,
tokenizer and `model_type`. If detection fails, VAGEN raises an error; set the value
explicitly, e.g. `trainer.model_adapter=qwen`.

## Shipped launchers

All are Sokoban recipes in `examples/train/sokoban/`. Each reads `MODEL` from the
environment, so `MODEL=<path> bash <launcher>` swaps in a checkpoint of the same family.

| Model | Launcher | `prompt_format` | Thinking |
|---|---|---|---|
| `Qwen/Qwen2.5-VL-3B-Instruct` | `train_default_gae_qwen25vl3b.sh` | `wm` | none |
| `Qwen/Qwen3-VL-4B-Instruct` | `train_default_gae_qwen3vl4b.sh`, `train_grpo_qwen3vl4b.sh` | `wm_think` | off |
| `Qwen/Qwen3.5-4B` | `train_default_gae_qwen35_4b.sh` | `wm_think` | off |
| `Qwen/Qwen3.5-4B` | `train_default_gae_qwen35_4b_think.sh` | `free_think` | on, budget 512 |
| `Qwen/Qwen3-0.6B` (text) | `train_grpo_qwen3_06b_lora_topp_filter_text.sh` | `wm_think` | off |
| `OpenGVLab/InternVL3_5-2B-hf` | `train_default_gae_internvl35_2b.sh` | `free_think` | prompted, budget 512 |
| `zai-org/GLM-4.6V-Flash` | `train_default_gae_glm46v_flash.sh` | `free_think` | on |

## Native-thinking models

Qwen3, Qwen3-VL, Qwen3.5 and GLM-4.6V reserve `<think>` for their own reasoning channel,
and their chat templates may open it before generation starts. Two settings decide what the
model writes:

- `data.apply_chat_template_kwargs.enable_thinking` (default `False`). `True` leaves
  `<think>` open in the prompt, so the reasoning is generated and trained. `False` makes
  Qwen3.5's template pre-close an empty `<think></think>`.
- `prompt_format`. `wm_think` is an optional thinking prefix followed by the full
  world-model response (required for [state reward](state-reward.md)); `free_think` is
  thinking followed by `<answer>`. Both accept a response that starts at `</think>`.

`wm_think` exists only on Sokoban; other environments use `free_think` for native thinking.
See [prompt formats](../reference/response-formats.md#prompt-formats).

### Per-turn budgets

Three per-turn keys in the [dataset YAML](../reference/dataset.md) bound a turn:

- `response_length_per_turn` becomes `max_tokens`, a hard cut the model is never told
  about; a long trace is often cut before `</think>`.
- `thinking_token_budget` makes the engine force `</think>` at exactly that many thinking
  tokens, so the turn still answers. It bounds the think block, not the response: keep
  `response_length_per_turn` well above it (the Qwen3.5 recipe uses 2048 vs 512).
- `stop_strings` ends the turn at a delimiter and keeps it. Default `["</answer>"]`.

`thinking_token_budget` needs the engine's reasoning flags. The launchers pass both blocks;
only the selected backend (`actor_rollout_ref.rollout.name`, default `sglang`) reads its own:

=== "SGLang"

    ```bash
    +actor_rollout_ref.rollout.engine_kwargs.sglang.reasoning_parser=qwen3 \
    +actor_rollout_ref.rollout.engine_kwargs.sglang.enable_strict_thinking=True
    ```

    VAGEN maps the budget to SGLang's `custom_params.thinking_budget`; the strict-thinking
    grammar enforces it.

=== "vLLM"

    ```bash
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_start_str="'<think>'" \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.reasoning_config.reasoning_end_str="'</think>'"
    ```

    vLLM refuses any request with `thinking_token_budget` unless `reasoning_config` is set.
    Keep the nested quotes: Hydra rejects a bare `<think>`.

## Model-family recipes

The launchers already carry these settings; keep them when you write your own.

**Qwen3.5 with thinking** (`train_default_gae_qwen35_4b_think.sh`) needs
`enable_thinking=True`, `prompt_format: free_think` with `thinking_token_budget: 512`
(in `train_sokoban_vision_free_think.yaml`), and the reasoning flags above; all three
are needed together. Size the response region for the episode: 5 turns × 2048 + 4
observations × 96 = 10624 ≤ `data.max_response_length=11264`.

**InternVL3.5** (`train_default_gae_internvl35_2b.sh`) has no `enable_thinking` switch in
its chat template, so the launcher removes the kwarg
(`"~data.apply_chat_template_kwargs.enable_thinking"`); the `free_think` prompt asks for
`<think>` and the reasoning flags above enforce the budget. It also sets
`actor_rollout_ref.model.use_fused_kernels=False` and, for vLLM,
`+actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.tie_word_embeddings=false` so
the separate language-model head loads.

**GLM-4.6V-Flash** (`train_default_gae_glm46v_flash.sh`):

- `data.apply_chat_template_kwargs.enable_thinking=True` and
  `actor_rollout_ref.rollout.logprobs_mode=raw_logprobs`.
- `export VERL_ENABLE_VLLM_GPTJ_MROPE_PATCH=1` fixes multimodal RoPE for GLM on vLLM 0.22
  and earlier.
- The dataset sets `strict_format: false` and `stop_strings: ["</answer>", "<|end_of_box|>"]`.
  GLM's native `<|begin_of_box|>...<|end_of_box|>` answer still executes but earns no
  format reward.

## Verify before a long run

Run the exact launcher once in validation-only mode, then check `format_correct_rate` and
`traj_success`. A near-zero `format_correct_rate` usually means `prompt_format`,
`enable_thinking` and the reasoning flags disagree.

```bash
bash examples/train/sokoban/train_default_gae_qwen35_4b_think.sh \
  trainer.val_only=true trainer.save_freq=-1 trainer.test_freq=-1
```
