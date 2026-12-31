# Long episodes

<p class="vg-summary">Train when an episode does not fit in one context, or should not.</p>

With `concat`, the whole episode stays in one conversation. Two other
[context policies](../concepts/context-policies.md) keep it short:

| Policy | What the model sees | Sokoban script |
|---|---|---|
| `compact` | Its own summary of earlier turns, and the turns since | `train_default_gae_compact_qwen25vl3b.sh` |
| `no_concat` | The latest observation only | `train_ppo_no_concat_qwen25vl3b.sh` |

FrozenLake has `train_ppo_no_concat_lora_qwen25vl3b.sh`, which adds LoRA.

## Run

```bash
bash examples/train/sokoban/train_default_gae_compact_qwen25vl3b.sh
bash examples/train/sokoban/train_ppo_no_concat_qwen25vl3b.sh
```

## Change it

- Set `trainer.compact_budget` between one turn and a whole episode. The Sokoban script uses
  `1200` tokens, with `300` for a summary. See
  [Sizing the compaction budgets](../concepts/context-policies.md#sizing-the-compaction-budgets).
- Both policies split an episode across rows, so keep one of VAGEN's
  [trajectory estimators](../concepts/advantage-estimators.md).
