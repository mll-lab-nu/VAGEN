# PPO

<p class="vg-summary">Train an actor and a critic. The default, and the place to start.</p>

PPO learns a critic next to the actor. `default_gae` puts the whole episode's reward on its
last token and estimates every token's advantage with GAE. It works with every
[context policy](../concepts/context-policies.md).

| Setting | Value in the scripts |
|---|---|
| `algorithm.adv_estimator` | `default_gae` |
| `critic.enable` | `True` |
| `data.train_batch_size` | `128` episodes a step (`32` on SpatialGym) |
| `actor_rollout_ref.rollout.n` | `1` |
| `trainer.n_gpus_per_node` | `4` (`8` on Navigation and SpatialGym) |

## Run

```bash
bash examples/train/sokoban/train_default_gae_qwen25vl3b.sh
```

There is a PPO script for [every environment](index.md#algorithms).

## Change it

- To put each reward on the token that earned it, set
  `algorithm.adv_estimator=token_level_gae`. For one advantage per turn, use `turn_level_gae`.
- The critic is a second model of the actor's size. If memory is short, use
  [GRPO](grpo.md), which has no critic.

[Advantage estimators](../concepts/advantage-estimators.md) compares all of them.
