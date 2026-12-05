"""Ends an episode after its configured turn budget.

The budget is the environment's property, so the environment enforces it rather than the
harness. Exhausting it is **truncation, not termination**: a truncated episode should
bootstrap from ``V`` of the state it stopped in. The wrapper reports it through
``info["truncated"]``, which ``GymEnvAdapter`` maps onto the ``truncated`` slot.
"""

from __future__ import annotations

from typing import Any

from vagen.envs._common.adapter import _accepts_response


class TurnLimit:
    """An environment that ends its own episode after ``max_turns`` steps."""

    def __init__(self, env: Any, max_turns: int):
        if int(max_turns) <= 0:
            raise ValueError(f"max_turns must be positive, got {max_turns!r}")
        self.env = env
        self.max_turns = int(max_turns)
        self.turns_taken = 0

    # ------------------------------------------------------------------ env facade
    async def reset(self, seed=None):
        self.turns_taken = 0
        return await self.env.reset(seed=seed)

    async def close(self):
        await self.env.close()

    async def system_prompt(self):
        return await self.env.system_prompt()

    def __getattr__(self, name):
        # Everything else (STATE_REWARD_SPEC, success, ...) belongs to the wrapped env.
        return getattr(self.env, name)

    async def step(self, action: str, response_token_ids=None, tokenizer=None):
        # Explicit token parameters so GymEnvAdapter forwards them through this wrapper.
        kwargs = {}
        if _accepts_response(self.env.step, via_kwargs=True):
            kwargs = {"response_token_ids": response_token_ids, "tokenizer": tokenizer}

        obs, reward, done, info = await self.env.step(action, **kwargs)
        self.turns_taken += 1

        if not done and self.turns_taken >= self.max_turns:
            done = True
            info = {**(info or {}), "truncated": True}
        return obs, reward, done, info
