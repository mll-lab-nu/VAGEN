# Bi-level GAE

<p class="vg-summary">Credit each turn for what it said and did, and discount between turns only.</p>

A long answer should not weaken the link between an action and its reward. `bi_level_gae` does
not discount inside a turn, and discounts once at each turn boundary. The scripts pair it with
[state reward](../guides/state-reward.md), which lands on the section it scores.

| Setting | Value in the scripts |
|---|---|
| `algorithm.adv_estimator` | `bi_level_gae` |
| `algorithm.gamma_turn` | `0.7` |
| `algorithm.lambda_turn` | `0.95` |
| `algorithm.bi_level_mix` | `0.75` |
| `state_reward.scorer` | `exact`, so no judge model is needed |
| `state_reward` rewards | `0.10` for perception and `0.10` for prediction |

## Run

```bash
bash examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh
bash examples/train/frozenlake/train_bi_level_gae_sr_qwen25vl3b.sh
```

Both run on 4 GPUs by default and train a critic.

## Change it

- [Estimator parameters](../concepts/advantage-estimators.md#bi_level_gae-parameters) explains
  each `algorithm` key.
- To score with an LLM judge, follow the steps in the header of either script.
