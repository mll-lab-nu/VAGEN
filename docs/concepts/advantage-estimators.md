# Advantage estimators

`algorithm.adv_estimator` decides how an episode's rewards become per-token advantages.
VAGEN registers five trajectory estimators alongside verl's own. The default,
`default_gae`, is ordinary GAE that works under every [context policy](context-policies.md).

## Why `default_gae`, not verl's `gae`

verl's estimators score one row at a time and treat every row end as terminal. Under
`no_concat` and `compact` a row is only part of an episode, so a per-row estimator would
credit each row as if the episode ended there. VAGEN's estimators first stitch an
episode's rows back into one trajectory and sums the episode's reward onto its last token.
Under `concat`, with reward only at the end of the episode, it matches verl's `gae` token for
token.

## Registered estimators

| Estimator | Credit assignment | Critic | Parameters (`algorithm.*`) |
|---|---|---|---|
| `default_gae` (default) | Token-level GAE, all episode reward on the last token | required | `gamma`, `lam` |
| `token_level_gae` | Token-level GAE, each reward on the token that earned it | required | `gamma`, `lam` |
| `turn_level_gae` | GAE over turns, advantage broadcast to the turn's tokens | required | `gamma`, `lam` (per turn) |
| `bi_level_gae` | Undiscounted token clock inside a turn, `gamma_turn` across turns | required | `gamma` (must be `1.0`), see below |
| `trajectory_grpo` | One advantage per episode, normalised within its group | none | `norm_adv_by_std_in_grpo` |
| verl's `gae`, `grpo`, `rloo`, ... | Per row | `gae` only | verl's |

`algorithm.gamma` and `algorithm.lam` default to `1.0`. `turn_level_gae` trains the critic
only on each turn's first token. `trajectory_grpo` and verl's `grpo` need
`actor_rollout_ref.rollout.n` > 1 to form a group.

All five VAGEN estimators work with every harness. verl's per-row estimators work only with
`concat`; a [custom harness](../customize/harness.md) declares which case it is through
`splits_episode_across_rows`.

### `bi_level_gae` parameters

`bi_level_gae` keeps `gamma=1` inside a turn and discounts only at turn boundaries
(`gamma_turn`), so the horizon does not shrink when the model writes more. The four keys are not in verl's
algorithm schema, so pass them with Hydra `+`; each must lie in `[0, 1]`.
`bi_level_gae` ignores `algorithm.lam`.

| Key | Default | Description |
|---|---|---|
| `++algorithm.gamma_turn` | `0.95` | Discount applied once per environment transition. |
| `++algorithm.lambda_turn` | `0.95` | GAE lambda at turn boundaries. |
| `++algorithm.lambda_token` | `1.0` | GAE lambda between tokens inside a turn. |
| `++algorithm.bi_level_mix` | `0.75` | Blend from token-clock GAE (`0`: no turn discount, `lambda_token` everywhere) to full bi-level GAE (`1`). |

A compaction summary ends a turn but no environment step follows it, so `bi_level_gae`
crosses that seam without discount. The reference recipe,
`examples/train/sokoban/train_bi_level_gae_sr_qwen25vl3b.sh`, uses:

```bash
algorithm.adv_estimator=bi_level_gae ++algorithm.gamma_turn=0.7 \
  ++algorithm.lambda_turn=0.95 ++algorithm.bi_level_mix=0.75
```

## Critic requirement

Every VAGEN GAE estimator needs `critic.enable=True`; without it VAGEN refuses to start
rather than train against all-zero values (verl enables the critic automatically only for
`gae`). The critic defaults to a copy of the actor, so a critic run holds two models of the
actor's size plus the rollout engine. `trajectory_grpo` needs no critic.

## Turn-level policy losses

`actor_rollout_ref.actor.policy_loss.loss_mode=turn_gspo` or `turn_ppo` clips one
importance ratio per turn instead of per token (`turn_gspo` uses the geometric mean of the
turn's token ratios). Both need the `turn_id` column that every VAGEN GAE estimator
publishes (`trajectory_grpo` does not), and
`actor_rollout_ref.model.external_lib=vagen.training.losses`. VAGEN checks both at startup.

## Truncated episodes

Episodes cut by `max_turns` or ended early by the harness are not bootstrapped: every
estimator starts its backward recursion from zero, so treat a time-limit cutoff as terminal
when you interpret returns.
