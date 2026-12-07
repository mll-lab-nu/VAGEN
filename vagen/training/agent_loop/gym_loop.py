"""One gym agent loop for every context policy.

How much history goes into the prompt, and whether a turn produces one row or many, is
the harness's decision, so there is one loop. What is left here is the glue verl needs:
build the environment, adapt it to the runner's contract, and turn the client's rows into ``AgentLoopOutput``.
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Any
from dataclasses import replace
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, cap_token_ids, register
from verl.utils.rollout_trace import rollout_trace_op

from vagen.training.agent_loop.base import VagenGymAgentLoopBase
from vagen.envs import build_env, state_reward_names
from vagen.training.agent_loop.verl_client import VerlClient
from vagen.harness import budget_mode, build_harness, resolve_harness
from vagen.harness.compact import CompactHarness
from vagen.harness._common.budget import (
    Budgets, check as check_budgets, context_limits, DEFAULT_MAX_ENV_RESPONSE,
    default_summary_budget,
)
from vagen.models import (
    image_token_ids, placeholder_blocks, truncate_keeping_images_whole,
    vision_sentinel_ids,
)
from vagen.rollout import EpisodeUnusable, run_episode
from vagen.envs._common.adapter import GymEnvAdapter
from vagen.training.tq_utils import ROLLOUT_SOURCE, trajectory_identity

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class SampledVisionToken(EpisodeUnusable, ValueError):
    """The policy emitted an image placeholder of its own accord. See
    ``GymLoop._refuse_sampled_vision_tokens``."""


def _stable_rollout_id(kwargs: dict[str, Any]) -> str:
    """Identify one repeated rollout without process-random UUIDs or hashes."""
    fields = (
        kwargs.get("env_name"),
        kwargs.get("seed"),
        kwargs.get(ROLLOUT_SOURCE),
        kwargs.get("traj_idx"),
    )
    payload = "\x1f".join("" if value is None else str(value) for value in fields)
    return "vagen-" + hashlib.blake2b(payload.encode("utf-8"), digest_size=16).hexdigest()


def _spans_within(spans, keep: int) -> tuple[list[tuple[int, int]], int]:
    """The spans that survive a truncation to ``keep``, and where the survivors end.

    A span that straddles the cut is dropped entirely rather than clipped, and the caller
    unmasks what is left of it. Clipping looked like the gentler option and is the worse
    one: the surviving fragment keeps mask 1, so it is trained on as if it were an action,
    while the reward -- which ``add_reward`` writes at ``scores[end - 1]`` -- is past the
    cut and dropped. The model is optimised on half a move, at reward zero.

    It is always the *last* turn, and the last turn is where the terminal reward lands.
    The response region ends on a model span (the next observation is only appended if it
    fits), so every overflow straddles one. Measured on a solve-at-turn-5 episode with a
    four-token overflow: 10.4 earned, 0.4 trained, the whole success reward gone. Under a
    group-relative estimator the rollouts that *solved* then get the group's most negative
    advantage, because the baseline moved with them.
    """
    out, safe_end = [], 0
    for start, end in spans or ():
        start, end = int(start), int(end)
        if start >= keep:
            break
        if end > keep:
            break            # straddles the cut: the whole turn goes
        out.append((start, end))
        safe_end = end
    return out, safe_end


# The name the dataset emits and configs/agent_v2.yaml dispatches on.
@register("gym_agent")
class GymLoop(VagenGymAgentLoopBase):
    """Runner + harness + client. The mode comes from config, not from the class."""

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        # V0 names these axes group_idx/traj_idx; V1 TransferQueue names the same
        # identities uid/session_id.  Normalize once at the rollout boundary so the
        # harness and environment remain completely unaware of the scheduler in use.
        kwargs = dict(kwargs)
        group_idx, traj_idx = trajectory_identity(kwargs)
        kwargs.setdefault("group_idx", group_idx)
        kwargs.setdefault("traj_idx", traj_idx)
        # No silent default: falling back to a single turn would look like a working
        # run whose episodes all stop after one step, which is nearly invisible --
        # every row is well-formed, just short. The same value constructs TurnLimit and
        # remains run_episode's backstop, so the environment and runner cannot drift.
        if not kwargs.get("max_turns"):
            raise KeyError(
                f"the dataset row for env {kwargs['env_name']!r} carries no max_turns; "
                f"available keys: {sorted(kwargs)}"
            )
        max_turns = int(kwargs["max_turns"])
        # The loop is the only thing that knows what one episode is: exactly this call.
        # Identity was being taken from (group_idx, traj_idx), which is the dataset's
        # axis, not ours -- measured at validation it was unique per row, so every row
        # grouped as its own one-turn episode. Minted here, alongside conversation_id
        # and turn_idx, so the three cannot disagree about what they identify.
        full_determinism = bool(
            self.config.actor_rollout_ref.rollout.get("full_determinism", False)
        )
        episode_id = _stable_rollout_id(kwargs) if full_determinism else uuid4().hex

        env_cls = self.resolve_env_class(kwargs["env_name"])
        # Whether descriptions are scored, and by which judge, is read from the
        # environment's own config block -- the same one evaluation builds from. The
        # trainer holds no state-reward settings and this loop passes none.
        env = GymEnvAdapter(
            build_env(env_cls, kwargs["config"], max_turns=max_turns),
            kwargs["env_name"], kwargs,
            score_names=state_reward_names(kwargs["config"]),
        )

        per_turn = min(int(kwargs.get("response_length_per_turn") or self.response_length), self.response_length)
        harness, budgets = self._build_harness(
            per_turn, max_turns,
            env_response=kwargs.get("max_env_response_per_turn") or kwargs.get("env_response_length"),
            per_turn_configured=bool(kwargs.get("response_length_per_turn")),
        )
        opening_limit, continuation_limit = context_limits(budget_mode(self._harness_mode()), budgets)
        # The client translates this backend-neutral key to vLLM's first-class argument
        # or SGLang's strict-thinking custom_params contract.
        if kwargs.get("thinking_token_budget"):
            sampling_params = {**sampling_params,
                               "thinking_token_budget": int(kwargs["thinking_token_budget"])}
        if kwargs.get("stop_strings"):
            sampling_params = {
                **sampling_params,
                "stop": list(kwargs["stop_strings"]),
                "include_stop_str_in_output": True,
            }
        client = VerlClient(
            self.server_manager,
            self.tokenizer,
            self.processor,
            model_adapter_name=self.config.trainer.get("model_adapter", "auto"),
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
            mm_processor_kwargs=self._get_mm_processor_kwargs(),
            sampling_params=sampling_params,
            request_id=episode_id if full_determinism else uuid4().hex,
            response_limit=per_turn,
            backend=str(self.config.actor_rollout_ref.rollout.get("name", "vllm")),
            full_determinism=full_determinism,
            rollout_seed=int(self.config.actor_rollout_ref.rollout.get("seed", 0)),
        )
        # What one call may hand the model that it did not generate. Enforced here rather
        # than left to the end of the episode, where an observation that did not fit shows
        # up as a truncated row and not as an oversized observation.
        client.opening_limit, client.continuation_limit = opening_limit, continuation_limit

        try:
            result = await run_episode(env, harness, client, seed=kwargs["seed"],
                                       max_turns=max_turns)
            # Inside the guard: `_outputs` can raise SampledVisionToken (EpisodeUnusable).
            return self._outputs(client, env, result, kwargs, episode_id, harness)
        except EpisodeUnusable as exc:
            # This rollout cannot be finished, and that is evidence about this rollout
            # rather than about the run. Letting it out takes the whole batch with it:
            # verl's asyncio.gather has no return_exceptions, so one unlucky environment
            # sample costs an entire training step.
            #
            # A configuration error is different -- it is evidence about every episode --
            # and BudgetError, ImagePlaceholderMismatch and the prompt overflow are
            # deliberately not EpisodeUnusable, so they still stop the run.
            logger.warning("[vagen] dropping episode %s: %s: %s",
                           episode_id, type(exc).__name__, exc)
            return []

    def _summary_request_len(self) -> int:
        """What the summary request costs as the client will actually send it.

        The bare string is not that: the client renders it as a chat turn, which adds the
        role header and the end marker -- 15 tokens against 23 on Qwen2.5-VL. The bound
        it appears in is stated exactly, so measuring the wrong thing by 8 tokens makes it
        exact and wrong. Rendered here the same way, and the wrapper the harness puts
        around the summary itself is charged too, since that also arrives as context.
        """
        turn = [{"role": "user", "content": CompactHarness.SUMMARY_REQUEST}]
        try:
            rendered = self.tokenizer.apply_chat_template(
                turn, add_generation_prompt=True, tokenize=True, return_dict=False,
                **self.apply_chat_template_kwargs,
            )
        except Exception:
            # A tokenizer with no chat template still needs a number; the bare string
            # under-counts, which is the safe direction for a ceiling and the unsafe one
            # for a bound, so say so rather than pretending the measurement happened.
            logger.warning("no chat template to measure the summary request with; "
                           "the compact peak bound is approximate")
            rendered = self.tokenizer.encode(CompactHarness.SUMMARY_REQUEST)
        return len(rendered) + len(self.tokenizer.encode(CompactHarness.SUMMARY_PREFIX + "\n\n"))

    def _placeholders(self):
        """The ids a picture sits behind, and the sentinels that bracket it.

        Cached: reading them is cheap but this runs per row, and the answer is a property
        of the model.
        """
        if getattr(self, "_ph_cache", None) is None:
            source = getattr(self, "processor", None) or getattr(self, "tokenizer", None)
            self._ph_cache = ((image_token_ids(source), vision_sentinel_ids(source))
                              if source is not None else (set(), set()))
        return self._ph_cache

    def _refuse_sampled_vision_tokens(self, row) -> None:
        """A picture the policy invented is not a picture.

        Nothing bans the vision vocabulary from a generation -- they are ordinary ids --
        so a model can sample ``<|vision_start|><|image_pad|>`` and there is no frame
        behind it. The placeholder count then exceeds the frame count and the row dies in
        ``get_rope_index`` with a bare ``IndexError: index 2 is out of bounds``, several
        layers from anything that names a cause.

        Refused as an unusable episode rather than a fatal one: it is the policy's output,
        not the configuration, and a model that does this occasionally should cost one
        rollout rather than the run. It is worth watching, though -- a model that has
        learned to emit image tokens is learning something the reward did not ask for.
        """
        placeholders, sentinels = self._placeholders()
        watched = placeholders | sentinels
        if not watched:
            return
        for start, end in row.response_spans or ():
            hit = {t for t in row.response_ids[int(start):int(end)] if int(t) in watched}
            if hit:
                raise SampledVisionToken(
                    f"the policy generated vision token(s) {sorted(hit)} inside its own "
                    f"response at [{start}, {end}). There is no frame behind them, so the "
                    f"placeholder runs and multi_modal_inputs stop being 1:1 and the row "
                    f"fails inside get_rope_index. Ban these ids at sampling "
                    f"(rollout.sampling_params) if the model keeps doing it."
                )

    def _split_frames(self, prompt_ids, images):
        """Which frames belong to the prompt region and which to the response region.

        ``client.images()`` hands back every frame in the conversation, but the two
        regions are cut separately, so each needs its own list. The boundary is a
        context/response seam -- ``prompt_len`` is set at the first response -- so it can
        never fall inside a picture.
        """
        images = list(images or [])
        if not images:
            return [], []
        placeholders, sentinels = self._placeholders()
        n = len(placeholder_blocks(prompt_ids, placeholders, sentinels))
        return images[:n], images[n:]

    def _truncate_response(self, response_ids, frames, hint):
        """Cut the response region to fit, never through a picture."""
        if len(response_ids) <= self.response_length:
            return list(response_ids), list(frames)
        placeholders, sentinels = self._placeholders()
        if frames and not placeholders:
            # No declared placeholder ids means no blocks are found, so every frame is
            # dropped and the row goes out with image-pad tokens and no pictures -- the
            # model attends to something it was never given, and nothing raises. The
            # guard below required `placeholders` to be non-empty, which is precisely
            # the case it needed to catch.
            raise ValueError(
                f"the response carries {len(frames)} image(s) but this model declares no "
                f"image placeholder ids, so the sequence cannot be cut without losing "
                f"them. Register the family in IMAGE_TOKEN_ADAPTERS.{hint}"
            )
        if frames and not sentinels and placeholders:
            # Without the sentinels a cut can orphan a run from its vision_start, which
            # rope then lays out as text -- silently, since every count still agrees.
            # Refuse rather than degrade into that.
            raise ValueError(
                f"the response is {len(response_ids)} tokens against "
                f"data.max_response_length={self.response_length} and carries images, but "
                f"this model declares no vision sentinels, so it cannot be cut safely.{hint}"
            )
        logger.warning("response of %d tokens exceeds data.max_response_length=%d; "
                       "truncating.%s", len(response_ids), self.response_length, hint)
        return truncate_keeping_images_whole(
            response_ids, self.response_length, keep="head",
            placeholders=placeholders, frames=frames, sentinels=sentinels, min_kept=1)

    def _overflow_hint(self) -> str:
        """What to change, in terms of the mode that is running.

        The budget is the same knob in every mode but the reason it was hit is not, and a
        message that only names ``max_response_length`` sends you to raise a number when
        the answer is usually to change how the context is being kept.
        """
        mode = self._harness_mode()
        fix = {
            "concat": "concat keeps every turn in one conversation, so the episode grows "
                      "without bound; switch trainer.harness to compact, lower the turn "
                      "limit, or raise the budget.",
            "compact": f"compact should have summarised before this; "
                       f"trainer.compact_budget={self.config.trainer.get('compact_budget')} "
                       f"is too close to the budget to leave room for the turn that "
                       f"crosses it, or a single turn exceeds it on its own.",
            "no_concat": "no_concat sends one turn per conversation, so a single "
                         "observation and response are over the budget on their own; "
                         "shrink the observation or raise the budget.",
        }.get(mode, "")
        return f" Running trainer.harness={mode}: {fix}" if fix else ""

    def _harness_mode(self) -> str:
        """Which context policy this run uses. One key: the old ``concat_multi_turn``
        boolean is deleted rather than deprecated, so a stale override is rejected by
        hydra rather than quietly outvoted by ``harness``."""
        return self.config.trainer.get("harness", None) or "concat"

    def _build_harness(self, per_turn: int, max_turns: int, env_response=None,
                       per_turn_configured: bool = True):
        """The policy, plus a check that the numbers it was given can produce an episode.

        Checked here rather than at startup because two of them -- ``max_turns`` and the
        per-turn budget -- come from the dataset row, so they are not known until an
        episode is about to run. Still before the rollout: every failure it reports is
        decidable from the numbers alone, and the alternative is a crash after the
        generation has been paid for, or a mode that quietly degenerates into a more
        expensive version of another one and reports nothing at all.
        """
        mode = self._harness_mode()
        compacting = issubclass(resolve_harness(mode), CompactHarness)
        # compact_budget is optional; unset means the response region is the trigger.
        m = None
        summary_budget = None
        if compacting:
            configured_m = self.config.trainer.get("compact_budget", None)
            m = int(configured_m) if configured_m else None
            configured = self.config.trainer.get("compact_summary_budget", None)
            if configured:
                summary_budget = int(configured)
            elif m:
                summary_budget = default_summary_budget(m, per_turn)
            else:
                # No trigger of its own: the response region is the bound, so reserve
                # against that rather than against a budget that does not exist.
                summary_budget = default_summary_budget(self.response_length, per_turn)

        b = Budgets(
            prompt_len=self.prompt_length,
            response_len=self.response_length,
            per_turn=per_turn,
            max_turns=max_turns,
            context=self.config.actor_rollout_ref.rollout.get("max_model_len", None),
            per_turn_configured=per_turn_configured,
            compact_budget=m,
            summary_budget=summary_budget,
            summary_request_len=self._summary_request_len(),
        )
        b = replace(b, env_response=int(env_response) if env_response else DEFAULT_MAX_ENV_RESPONSE)
        check_budgets(budget_mode(mode), b)

        # Every mode gets the region (so generation is bounded by the room left) and a
        # floor, the smallest generation worth making. The floor must stay a small
        # fraction of the region: `per_turn` can be the whole response length, and a floor
        # that large would end every episode after one turn. Erring small is safe -- a
        # squeezed generation is handled by truncation.
        room = dict(response_len=self.response_length,
                    floor=min(per_turn, max(1, self.response_length // 4)))
        if compacting:
            # compact_budget is an optional second trigger on top of the region.
            return build_harness(
                mode, budget=m, summary_budget=summary_budget,
                summary_request_len=b.summary_request_len, **room,
            ), b
        return build_harness(mode, **room), b

    def _outputs(self, client, env, result, kwargs, episode_id: str,
                 harness) -> list[AgentLoopOutput]:
        rows = client.rows()
        outputs = []
        # Environments may opt static episode facts into the rollout artifact without
        # putting them in the model-visible prompt.  Keep this as an opaque dictionary:
        # the harness still speaks only messages and the trainer does not need to know
        # what an identifier in it means.
        rollout_metadata = (getattr(result, "info", {}) or {}).get(
            "rollout_metadata", {}
        ) or {}
        if not isinstance(rollout_metadata, dict):
            raise TypeError(
                "environment info['rollout_metadata'] must be a dict, got "
                f"{type(rollout_metadata).__name__}"
            )
        finalize_state_scores = getattr(env, "finalized_state_scores", None)
        state_scores = (
            finalize_state_scores(result.turns)
            if callable(finalize_state_scores)
            else dict(getattr(env, "state_scores", {}))
        )
        # One row is one conversation, numbered by the ordinal it was opened with.
        for row in rows:
            conversation_id = row.ordinal
            images = client.images(row.conversation_id)
            # A raw slice can land inside an image-placeholder run, so (like verl) a
            # multimodal sequence is never sliced. Text overflows raise too: an episode
            # that does not fit means the context policy and the budget disagree.
            mm = bool(images)
            over = (len(row.prompt_ids) > self.prompt_length
                    or len(row.response_ids) > self.response_length)
            hint = self._overflow_hint() if over else ""  # only built when it will be read

            # The prompt is the opening call (system prompt + first observation, plus a
            # summary under compaction); a cut would take the instructions.
            prompt_ids = cap_token_ids(
                row.prompt_ids, self.prompt_length, multimodal=mm, keep="tail",
                what="prompt", budget_name="data.max_prompt_length",
                on_overflow="raise", hint=hint,
            )
            # The response is truncated rather than refused: only observations (mask 0)
            # can overflow, since the model's own tokens are bounded by max_new_tokens.
            self._refuse_sampled_vision_tokens(row)
            prompt_frames, response_frames = self._split_frames(row.prompt_ids, images)
            response_ids, response_frames = self._truncate_response(
                row.response_ids, response_frames, hint)
            images = prompt_frames + response_frames
            keep = len(response_ids)
            spans, safe_end = _spans_within(row.response_spans, keep)
            # Whatever is left of a dropped turn is context, not an action.
            mask = list(row.response_mask[:keep])
            scores = list(row.scores[:keep])
            for i in range(safe_end, len(mask)):
                mask[i] = 0
                # The scores go with the mask: a state reward near a dropped turn's start
                # would otherwise survive in token_level_scores (metrics, filter) while
                # never being trained on.
                scores[i] = 0.0
            outputs.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                    response_mask=mask,
                    # "images", plural: verl silently ignores the singular key.
                    multi_modal_data={"images": images} if images else {},
                    # Zero logprobs are legitimate (probability-1 tokens); completeness is
                    # recorded explicitly on the tape.
                    response_logprobs=(row.logprobs[:keep]
                                       if getattr(row, "logprobs_complete", any(row.logprobs))
                                       else None),
                    # verl's metrics read the sum; `per_token_reward` is what trains.
                    reward_score=float(sum(scores)),
                    num_turns=1,
                    metrics={},
                    extra_fields={
                        # Every row publishes the same keys: verl reads the key set off
                        # row 0 and indexes every other row with it. Missing measurements
                        # are NaN, not absent and not 0.
                        "reward_extra_info": {
                            "traj_success": float(env.success),
                            # Lets validation trajectories be replayed on the exact map.
                            "env_seed": int(kwargs.get("seed", -1)),
                            "state_reward_episode_mean": float(
                                getattr(env, "state_reward_aggregation", "per_turn")
                                == "episode_mean"
                            ),
                            "state_reward_horizon": float(
                                getattr(env, "state_reward_horizon", 1)
                            ),
                            **{
                                f"{k}_reward": v
                                for k, v in state_scores.items()
                            },
                            # Fraction of turns the environment judged well-formed.
                            # getattr: `env` may be a test fake rather than the adapter.
                            "format_correct_rate": (
                                getattr(env, "turns_well_formed", 0) / getattr(env, "turns_seen", 0)
                                if getattr(env, "reports_format", False) and getattr(env, "turns_seen", 0)
                                else float("nan")
                            ),
                            # Tokens the model itself wrote per turn. `response_length/mean`
                            # also counts the interleaved observations, so it cannot tell
                            # a more verbose policy from a different rendering.
                            "model_tokens_per_turn": (
                                sum(int(e) - int(b) for b, e in spans) / max(1, len(spans))
                                if spans else float("nan")
                            ),
                        },
                        "image_data": images,
                        # Static per-episode facts for the rollout dump; metadata, not metrics.
                        "rollout_metadata": dict(rollout_metadata),
                        # Per-token scores, capped with the response they index. Not named
                        # token_level_scores, which would collide with verl's tensor.
                        "per_token_reward": scores,
                        # The conversation ended in a compaction summary, not an env step.
                        "ends_with_summary": row.conversation_id in harness.summarised_conversations,
                        "episode_id": episode_id,
                        "group_idx": kwargs["group_idx"],
                        "traj_idx": kwargs["traj_idx"],
                        "turn_idx": conversation_id,
                        "conversation_id": conversation_id,
                        # (start, end) per turn within this conversation, clipped with the
                        # response they index.
                        "response_spans": spans,
                        # num_turns is 1 per row by construction; this is the real count.
                        "episode_turns": int(result.turns),
                        # The policy-version interval this row was generated under (V1
                        # staleness); a conversation can span several abort/resume cycles.
                        "min_global_steps": getattr(row, "min_global_steps", None),
                        "max_global_steps": getattr(row, "max_global_steps", None),
                    },
                )
            )
        return outputs
