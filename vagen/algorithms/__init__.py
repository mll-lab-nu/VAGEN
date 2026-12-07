"""Training-algorithm facade and registry."""

from vagen.algorithms._common import *  # noqa: F401,F403

# Importing each estimator package is what registers it.
from vagen.algorithms import (  # noqa: F401
    bi_level_gae,
    default_gae,
    token_level_gae,
    trajectory_grpo,
    turn_level_gae,
)

__all__ = [
    "ALGORITHMS",
    "AlgorithmSpec",
    "AdvantageInputs",
    "AdvantageOutputs",
    "CRITIC_ESTIMATORS",
    "PUBLISHES_TURN_ID",
    "SENTINEL_RETURN_ESTIMATORS",
    "TRAJECTORY_ESTIMATORS",
    "UNDISCOUNTED_ESTIMATORS",
    "advantage_estimator",
    "needs_critic",
    "needs_value_mask",
    "publishes_turn_id",
    "register_algorithm",
    "register_trajectory_adv_est",
    "registered_algorithms",
    "requires_undiscounted",
    "spans_rows",
]
