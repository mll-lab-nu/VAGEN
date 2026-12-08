# Context policies

An episode is many turns; a training row is one conversation. The **context policy**
(`trainer.harness`) decides how the turns of an episode map onto rows, and therefore what
context the model sees at each turn. Start with `concat`; switch when episodes outgrow
the response region or when you want to study context management itself.

| Harness | One episode becomes | The model sees at turn *t* | Use when |
|---|---|---|---|
| `concat` (default) | one row | the full history | the episode fits in `data.max_response_length` |
| `no_concat` | one row per turn | the system prompt and the latest observation | history is not needed, or will not fit |
| `compact` | one row per conversation, summarised and reopened when full | the system prompt, the latest summary, and the turns since | long episodes that must keep their context |

Select a harness on any launcher with one override:

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh trainer.harness=no_concat
```

Ready-made Sokoban scripts for each harness are `train_default_gae_qwen25vl3b.sh`,
`train_ppo_no_concat_qwen25vl3b.sh`, and `train_default_gae_compact_qwen25vl3b.sh` in
`examples/train/sokoban/`. `no_concat` and `compact` split an episode across rows, so they
need one of VAGEN's [trajectory estimators](advantage-estimators.md); the trainer refuses
verl's per-row estimators with them at startup.

## `concat`

Every observation and response is appended to one message list, so the whole episode is
one row. The episode's responses and every observation after the first share
`data.max_response_length`; each generation is capped by the room left.

```text
row 0:  [sys, obs_0] -> resp_0, obs_1, resp_1, obs_2, resp_2, ...
         prompt         response region
```

If `max_turns × response_length_per_turn` exceeds `data.max_response_length`, VAGEN warns
at the first episode: late turns get a shrinking allowance, and a turn that would not fit
ends the episode.

## `no_concat`

Each turn opens a fresh conversation containing only the system prompt and the current
observation. A row is one turn, so `data.max_response_length` only has to hold one
response; the Sokoban script sets it to 800.

```text
row 0:  [sys, obs_0] -> resp_0
row 1:  [sys, obs_1] -> resp_1
row 2:  [sys, obs_2] -> resp_2
```

## `compact`

The conversation grows as in `concat` until it is full. The harness then asks the policy
to summarise the conversation and reopens a new one seeded with the system prompt, the
summary, and the next observation. The summary is an ordinary generation, trained with
everything else, so the policy learns what to keep. This is closely related to
CompactionRL ([arXiv:2607.05378](https://arxiv.org/abs/2607.05378)).

```text
row 0:  [sys, obs_0] -> resp_0, obs_1, resp_1, "Summarise ..." -> summary_1
row 1:  [sys, "Summary so far: " summary_1 + obs_2] -> resp_2, obs_3, resp_3, ...
```

Before it appends the next observation, the harness compacts when either trigger fires
(never before a conversation's first turn):

1. **Response region.** The next observation, a minimal generation, and the summary
   reserve no longer fit in `data.max_response_length`.
2. **`trainer.compact_budget`.** The conversation's total token count, prompt included,
   would reach `compact_budget`.

### Sizing the compaction budgets

| Key | Default | Description |
|---|---|---|
| `trainer.compact_budget` | `4000` | Second trigger, in total conversation tokens. `null` leaves only the response-region trigger. |
| `trainer.compact_summary_budget` | `null` | Largest summary, in tokens. `null` derives `max(1, min(response_length_per_turn, compact_budget // 4))`, or `data.max_response_length // 4` when `compact_budget` is `null`. |

Size `compact_budget` between two bounds:

- **Above** the system prompt plus a summary plus more than one turn. Otherwise
  conversations close after one turn, the episode raises `CompactionMakesNoProgress` and is
  dropped, and if every episode does, the batch is empty.
- **Below** a whole episode. If the whole episode fits, compaction never fires and the run
  behaves like `concat`.

The default `4000` can hold a whole 5-turn Sokoban episode, so the compact Sokoban script
sets `trainer.compact_budget=1200` and `trainer.compact_summary_budget=300`. VAGEN also
checks at startup that the summary fits in `response_length_per_turn` and that a summary
plus one full turn fits in `data.max_response_length`.

To write your own context policy, see [Custom harness](../customize/harness.md).
