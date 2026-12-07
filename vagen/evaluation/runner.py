from __future__ import annotations
import asyncio
import functools
import logging
import os
import uuid
from typing import Any, Dict, List, Optional

from vagen.evaluation.workflow import GenericVisionInferenceWorkflow
from vagen.evaluation.backends import REGISTRY
from vagen.evaluation.backends._common.retry import ThrottledAdapter, ThrottleRetryPolicy
from vagen.evaluation.summary import NORMAL_FINISH_REASONS, write_rollouts_summary_from_dump

logger = logging.getLogger("vagen.evaluation.runner")

__all__ = ["NORMAL_FINISH_REASONS", "run_eval_parallel"]


@functools.lru_cache(maxsize=None)
def _load_sizers(name):
    """``(processor, tokenizer)`` for a model id or path; either may be None.

    Cached: every episode of a run asks for the same model, and loading is slow and blocks
    the event loop. A processor prices frames exactly; a tokenizer alone still fixes the
    text; with neither, the client estimates from characters.
    """
    if not name:
        return None, None
    processor = tokenizer = None
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(name)
    except Exception as exc:  # noqa: BLE001 - text-only models have no processor
        logger.info("no processor for %r (%s); frames will be estimated", name, exc)
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("could not load a tokenizer for %r (%s); sizes will be estimated "
                       "from characters", name, exc)
    return processor, tokenizer


async def run_eval_parallel(
    jobs: List[Dict[str, Any]],
    *,
    backend: str,
    backend_cfg: Dict[str, Any],
    model: str,
    default_max_turns: int,
    dump_dir: Optional[str] = "./rollouts",
    max_concurrent_jobs: int = 4,
    live_summary: bool = False,
) -> List[Dict[str, Any]]:
    """Run every job against one backend, returning one record per job.

    No job exception aborts the batch: a failure comes back as a record with ``error``.
    With ``live_summary``, each tag's summary.json is refreshed as episodes finish.
    """
    client = REGISTRY.build_client(backend, backend_cfg)
    episode_gate = asyncio.Semaphore(max(1, max_concurrent_jobs))
    policy = ThrottleRetryPolicy(
        max_retries=int(backend_cfg.get("max_retries", 6)),
        min_backoff=float(backend_cfg.get("min_backoff", 0.5)),
        max_backoff=float(backend_cfg.get("max_backoff", 8.0)),
        # One request gate shared by every episode: it is the API's rate limit.
        shared_gate=asyncio.BoundedSemaphore(max(1, int(backend_cfg.get("max_concurrency", 2)))),
    )

    async def _runner(data: Dict[str, Any]) -> Dict[str, Any]:
        """One job; never raises, so one malformed job cannot discard finished ones."""
        try:
            return await _run_one(data)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Job setup failed for env=%s seed=%s",
                             data.get("env_name"), data.get("seed"))
            return {"rollout_id": f"ERR-{uuid.uuid4().hex[:8]}", "seed": data.get("seed"),
                    "tag_id": data.get("tag_id"), "split": data.get("split"),
                    "env_name": data.get("env_name"), "success": False,
                    "num_turns": 0, "cumulative_reward": 0.0, "rewards": [],
                    "terminated": False, "finish_reason": "setup_error",
                    # main() reports off "error"; the summary reads "error_details".
                    "error": repr(exc),
                    "error_details": {"error": repr(exc), "error_type": type(exc).__name__}}

    async def _run_one(data: Dict[str, Any]) -> Dict[str, Any]:
        adapter = ThrottledAdapter(REGISTRY.build_adapter(backend, client=client, model=model),
                                   policy)
        tag_id = data.get("tag_id")
        if tag_id is None:
            raise ValueError(f"Env '{data.get('env_name')}' is missing tag_id.")
        if not isinstance(tag_id, (int, str)):
            tag_id = str(tag_id)
        data["tag_id"] = tag_id

        turn_limit = int(data.get("max_turns", default_max_turns))
        # Not an assert: `python -O` would strip it and max_turns=0 would report 0-turn episodes.
        if turn_limit <= 0:
            raise ValueError(f"max_turns={turn_limit} for env '{data.get('env_name')}'")

        episode_metadata = {k: data.get(k) for k in ("tag_id", "split", "env_name")
                            if data.get(k) is not None}
        episode_metadata["max_turns"] = turn_limit

        tag_dump_dir: Optional[str] = None
        if dump_dir:
            tag_dump_dir = os.path.join(dump_dir, f"tag_{tag_id}")
            os.makedirs(tag_dump_dir, exist_ok=True)

        processor, tokenizer = _load_sizers(data.get("tokenizer") or model)
        wf = GenericVisionInferenceWorkflow(
            adapter=adapter,
            dump_dir=dump_dir,
            chat_config=data.get("chat_config") or {},
            harness=data.get("harness", "concat"),
            response_length_per_turn=data.get("response_length_per_turn"),
            max_response_length=data.get("max_response_length"),
            max_env_response_per_turn=data.get("max_env_response_per_turn"),
            compact_budget=data.get("compact_budget"),
            compact_summary_budget=data.get("compact_summary_budget"),
            tokens_per_image=data.get("tokens_per_image"),
            processor=processor,
            tokenizer=tokenizer,
        )
        async with episode_gate:
            logger.info("Job start env=%s tag=%s seed=%s config=%s",
                        data.get("env_name"), tag_id, data.get("seed"), data.get("env_config"))
            try:
                result = await wf.arun_episode(
                    env_cls=data["env_cls"],
                    env_config=data["env_config"],
                    seed=data["seed"],
                    dump_override=tag_dump_dir,
                    max_turns=turn_limit,
                    episode_metadata=episode_metadata,
                )
                for k, v in episode_metadata.items():
                    result.setdefault(k, v)
                logger.info("Job finish env=%s tag=%s seed=%s config=%s rid=%s reason=%s",
                            data.get("env_name"), tag_id, data.get("seed"),
                            data.get("env_config"), result.get("rollout_id"),
                            result.get("finish_reason"))
                return result
            except Exception as e:
                logger.exception("Job error env=%s tag=%s seed=%s: %s",
                                 data.get("env_name"), tag_id, data.get("seed"), e)
                failure = {"rollout_id": f"ERR-{uuid.uuid4().hex[:8]}", "error": repr(e),
                           "seed": data.get("seed"), **episode_metadata}
                if tag_dump_dir:
                    failure["dump_dir"] = tag_dump_dir
                return failure

    tasks = [asyncio.create_task(_runner(j["data"])) for j in jobs]
    results: List[Dict[str, Any]] = []
    for fut in asyncio.as_completed(tasks):
        item = await fut
        results.append(item)
        tag_val = item.get("tag_id")
        if live_summary and dump_dir and tag_val is not None:
            try:
                # model=...: a dump directory can hold several checkpoints' rollouts.
                write_rollouts_summary_from_dump(dump_dir=os.path.join(dump_dir, f"tag_{tag_val}"),
                                                 filename="summary.json", model=model)
            except Exception:  # noqa: BLE001 - summary writing must never fail the run
                logger.warning("live summary refresh failed for tag %s", tag_val, exc_info=True)
    return results
