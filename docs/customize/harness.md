# Custom harness

Write a harness when none of the built-in [context policies](../concepts/context-policies.md)
shows the model the context you want, for example a sliding window, a scratchpad, or
several conversations per episode. Training and evaluation run the same harness code.

## The `BaseHarness` contract

Subclass `vagen.harness.BaseHarness` and implement one coroutine:

```python
async def run_episode(self, client, env) -> None: ...
```

The harness never touches token ids, rows, or rewards. `env` is VAGEN's wrapper around
your [`GymImageEnv`](environment.md): it turns observations into chat messages and splits
`done` into terminated and truncated.

| Call | Returns | Notes |
|---|---|---|
| `await env.reset()` | `(observation, info)` | The first observation, already a chat message. |
| `await env.system_prompt()` | message | The environment's standing instructions. |
| `await env.step(response)` | `(observation, reward, terminated, truncated, info)` | Pass the `Response`, not its text; rewards align to its token ids. |
| `env.truncate(reason)` | `None` | End the episode early as truncated. |
| `await client.create(messages, **self.sampling(limit))` | `Response` | `.text`, `.is_empty`, `.conversation_id`, `.usage.response_tokens`, `.usage.total_tokens`. |
| `client.measure(messages)` | `int` | Tokens these messages would add, without recording them. |

- **Conversations become rows.** `client.create` continues the recorded conversation whose
  message list is the longest prefix of `messages`. Any other list opens a new
  conversation, and each conversation becomes one training row.
- **Budget.** `BaseHarness` sets `self.response_len` (the per-turn cap) and `self.floor`
  (the smallest useful generation). `self.generation_limit(self.response_len, self.floor, spent)`
  returns the room left in the current conversation's response region
  (`data.max_response_length` minus `spent`), or `0` when it is below `self.floor`. `self.sampling(limit)` turns
  it into sampling parameters.
- **`splits_episode_across_rows`** (default `True`): set it to `False` only if an episode
  is always one conversation. `True` requires a trajectory
  [estimator](../concepts/advantage-estimators.md), such as `default_gae` or `bi_level_gae`.
- **`self.summarised_conversations`**: add the `conversation_id` of a conversation that
  ended in a summary rather than an environment step, so `bi_level_gae` does not treat that
  seam as a transition. `CompactHarness` does this.

Subclass the built-in closest to your policy: VAGEN's token-budget checks treat a custom
harness as the built-in it inherits from (`CompactHarness`, `NoConcatHarness`, otherwise
`concat`).

## A minimal harness

This harness opens a fresh conversation every turn, like `no_concat`, but carries the
previous response forward as a note:

```python title="mypkg/harnesses.py"
from vagen.harness import NoConcatHarness
from vagen.harness._common import user


class MemoHarness(NoConcatHarness):
    async def run_episode(self, client, env) -> None:
        observation, _info = await env.reset()
        system = await env.system_prompt()
        memo = None

        while True:
            messages = [system]
            if memo is not None:
                messages.append(user(f"Your previous response:\n{memo}"))
            messages.append(observation)

            # A fresh conversation has spent none of its response region.
            limit = self.generation_limit(self.response_len, self.floor, 0)
            if limit == 0:
                env.truncate("no_room")
                return
            response = await client.create(messages, **self.sampling(limit))
            if response.is_empty:
                env.truncate("empty_generation")
                return

            observation, _reward, terminated, truncated, _info = await env.step(response)
            if terminated or truncated:
                return
            memo = response.text
```

The note is part of each new prompt, so it counts against `data.max_prompt_length`
(default `1000`); raise that if needed. The harness is constructed with keyword arguments
only; if you override `__init__`, accept `**kwargs` and pass them to `super().__init__`.

## Activate it

Make `mypkg` importable where VAGEN runs (for example `pip install -e .`), then name the
harness by import path, `module:Class`. This needs no registration and works in every
Ray worker and in evaluation.

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    trainer.harness=mypkg.harnesses:MemoHarness
```

```yaml title="Evaluation config"
envs:
  - name: Sokoban
    harness: mypkg.harnesses:MemoHarness
    # ... the rest of the env entry
```

To use a short name instead, decorate the class with `@register_harness("memo")` (from
`vagen.harness`) and set `trainer.harness=memo actor_rollout_ref.model.external_lib=mypkg.harnesses`
so every worker imports the module. Evaluation imports nothing for you, so use the import
path there.

## Verify

Run one validation pass, then inspect the generations in W&B or under
`trainer.validation_data_dir` to confirm the model sees the context you intended:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh \
    trainer.harness=mypkg.harnesses:MemoHarness \
    trainer.val_only=true trainer.save_freq=-1 trainer.test_freq=-1
```
