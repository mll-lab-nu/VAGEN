from __future__ import annotations
from typing import Any, Dict, List, Optional
from PIL import Image
import os
import base64
import hashlib
import json
import asyncio
import uuid
import logging

from vagen.evaluation.backends import EvaluationBackend
from vagen.evaluation.backends._common.rendering import parse_data_url, pil_to_dataurl_png, _now_tag
from vagen.evaluation.serialization import sanitize_for_json
from vagen.envs import GymEnvAdapter
from vagen.rollout import run_episode
from vagen.envs import build_env, state_reward_names
from vagen.evaluation.client import ChatClient
from vagen.harness import build_harness, resolve_harness
from vagen.harness.compact import CompactHarness
from vagen.harness._common.budget import DEFAULT_MAX_ENV_RESPONSE, default_summary_budget

logger = logging.getLogger(__name__)

_TEXT_PARTS = ("text", "input_text", "output_text")


class GenericVisionInferenceWorkflow:
    """Drive a Gym-like vision environment with an EvaluationBackend."""

    def __init__(
        self,
        adapter: EvaluationBackend,
        dump_dir: Optional[str] = None,
        success_keys: Optional[List[str]] = None,
        success_threshold: float = 0.99,
        chat_config: Optional[Dict[str, Any]] = None,
        harness: str = "concat",
        response_length_per_turn: Optional[int] = None,
        max_response_length: Optional[int] = None,
        max_env_response_per_turn: Optional[int] = None,
        compact_budget: Optional[int] = None,
        compact_summary_budget: Optional[int] = None,
        tokenizer: Any = None,
        processor: Any = None,
        tokens_per_image: Optional[int] = None,
    ):
        self.adapter = adapter
        self.dump_dir = dump_dir
        # Resolved now so a bad name fails once at construction, not once per rollout.
        resolve_harness(harness)
        self.harness_name = harness
        self.response_length_per_turn = response_length_per_turn
        self.max_response_length = max_response_length
        self.max_env_response_per_turn = max_env_response_per_turn
        self.compact_budget = compact_budget
        self.compact_summary_budget = compact_summary_budget
        self.tokenizer = tokenizer
        self.processor = processor
        # Feeds the compaction trigger too; see client.DEFAULT_TOKENS_PER_IMAGE.
        self.tokens_per_image = tokens_per_image
        self.success_keys = success_keys or ["success", "is_success", "solved"]
        self.success_threshold = success_threshold
        self.chat_config = dict(chat_config or {})
        if self.dump_dir:
            os.makedirs(self.dump_dir, exist_ok=True)

    async def _dump(
        self,
        rid: str,
        messages: List[Dict[str, Any]],
        assistant_texts: List[str],
        user_imgs_per_turn: List[List[Image.Image]],
        metrics: Optional[Dict[str, Any]] = None,
        dump_root: Optional[str] = None,
        conversations: Optional[List[List[Dict[str, Any]]]] = None,
        raw_responses: Optional[List[List[Any]]] = None,
    ) -> None:
        """Persist the rollout: ``sft.json``, ``transcript.txt``, ``images/``, ``metrics.json``,
        ``raw_responses.json`` (the model's raw API responses, one list per conversation).

        ``sft.json`` is the machine-readable record AND the training format: one
        LLaMA-Factory sharegpt sample per conversation the client opened -- under no_concat
        that is one per turn, under concat one per episode -- with ``<image>`` placeholders
        in the text and file paths in ``images``.

        Images are stored once each under ``images/<hash>.png``, including frames never sent
        to the model (usually the final observation).
        """
        base_dir = dump_root or self.dump_dir
        if not base_dir:
            return
        folder = os.path.join(base_dir, rid)
        os.makedirs(os.path.join(folder, "images"), exist_ok=True)
        if metrics is not None:
            metrics = sanitize_for_json(metrics)

        saved: Dict[str, str] = {}   # sha1 -> relative path

        def store(part: Dict[str, Any]) -> Optional[str]:
            """Write the image of an image part once; return its path relative to the rollout folder."""
            url = (part.get("image_url") or {}).get("url") if isinstance(part.get("image_url"), dict) else part.get("image_url")
            parsed = parse_data_url(url) if isinstance(url, str) else None
            if parsed is None:
                return url if isinstance(url, str) else None
            raw = base64.b64decode(parsed[1])
            digest = hashlib.sha1(raw).hexdigest()[:16]
            if digest not in saved:
                rel = f"images/{digest}.{'png' if 'png' in parsed[0] else 'jpg'}"
                with open(os.path.join(folder, rel), "wb") as f:
                    f.write(raw)
                saved[digest] = rel
            return saved[digest]

        def sft_sample(conv: List[Dict[str, Any]], index: int) -> Dict[str, Any]:
            """LLaMA-Factory sharegpt (role/content) sample: text with <image> markers + image paths."""
            out_msgs, images = [], []
            for m in conv:
                c = m.get("content")
                if isinstance(c, list):
                    text = []
                    for p in c:
                        if p.get("type") in _TEXT_PARTS:
                            text.append(p.get("text", ""))
                        elif p.get("type") in ("image_url", "input_image"):
                            path = store(p)
                            if path:
                                images.append(path)
                                text.append("<image>")
                    content = "".join(text)
                else:
                    content = c or ""
                out_msgs.append({"role": m.get("role", ""), "content": content})
            return {"messages": out_msgs, "images": images, "meta": {"rollout_id": rid, "conversation": index}}

        def to_line(m: Dict[str, Any]) -> str:
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(p.get("text", "") for p in c if p.get("type") in _TEXT_PARTS)
            return f"{m.get('role', '').upper()}: {(c or '').strip()}"

        def write_json(name: str, obj: Any) -> None:
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=2)

        def write_episode() -> None:
            # Off the event loop: decoding, hashing and writing every frame is slow.
            write_json("assistant_texts.json", assistant_texts)
            if raw_responses is not None:
                write_json("raw_responses.json", sanitize_for_json(raw_responses))
            # Without `conversations` (an error before the first call) fall back to one
            # sample holding whatever was sent.
            if conversations or messages:
                samples = [sft_sample(conv, i) for i, conv in enumerate(conversations or [messages]) if conv]
                if metrics is not None:
                    for smp in samples:
                        smp["meta"]["success"] = metrics.get("success")
                        smp["meta"]["finish_reason"] = metrics.get("finish_reason")
                write_json("sft.json", samples)
            # Frames in no message, encoded like the adapter so a sent frame is not stored twice.
            for imgs in user_imgs_per_turn:
                for img in imgs:
                    store({"image_url": {"url": pil_to_dataurl_png(img)}})
            with open(os.path.join(folder, "transcript.txt"), "w", encoding="utf-8") as f:
                f.write("\n\n".join(to_line(m) for m in messages))
            if metrics is not None:
                write_json("metrics.json", metrics)

        await asyncio.to_thread(write_episode)

    def _build_harness(self):
        """The harness, and the per-call observation ceiling the client enforces.

        ``response_len`` is opt-in (``max_response_length``), not ``per_turn * max_turns``:
        under concat the observations share that region, so the product ends episodes early.
        Unset, there is no accounting -- the closed-API case. The floor matches training's
        ``min(per_turn, response_len // 4)``.
        """
        per_turn = self.response_length_per_turn
        response_len = self.max_response_length

        kw = {"response_len": response_len}
        if per_turn and response_len:
            kw["floor"] = min(per_turn, max(1, response_len // 4))
        elif per_turn:
            kw["floor"] = per_turn
        if issubclass(resolve_harness(self.harness_name), CompactHarness):
            budget = self.compact_budget
            if not budget and not response_len:
                # Neither trigger could fire, so it would silently run as concat.
                raise ValueError(
                    "harness: compact needs compact_budget (or max_response_length) in the "
                    "eval config. With neither, no trigger can fire and it runs as concat."
                )
            summary = self.compact_summary_budget or default_summary_budget(
                budget or response_len, per_turn or budget or response_len)
            kw.update(budget=budget, summary_budget=summary)
        continuation = self.max_env_response_per_turn
        if continuation is None:
            continuation = DEFAULT_MAX_ENV_RESPONSE
        return build_harness(self.harness_name, **kw), continuation

    def _finish_reason(self, outcome, adapted: "_Recording", turn_limit: int) -> str:
        if adapted.env_error:
            # The adapter reports a crashed env as done; it must not read as solved.
            return "env_error"
        if outcome.terminated:
            return "done"
        if outcome.turns == 0 and not adapted.rewards:
            # The endpoint returned nothing before the first step: not a completed episode.
            return "empty_generation"
        if outcome.turns >= turn_limit:
            # run_episode also marks this as truncated; the count separates it from no_room.
            return "max_turns"
        if outcome.truncated:
            # The harness names why it stopped via truncate(reason).
            return (outcome.info or {}).get("rollout_stop_reason") or "no_room"
        return "max_turns"

    async def arun_episode(
        self,
        env_cls,
        env_config,
        seed,
        *,
        rollout_id: Optional[str] = None,
        dump_override: Optional[str] = None,
        max_turns: int = 1,
        episode_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a single rollout and return episode results. Never raises."""
        # Same factory training uses, so envs[].config.state_reward means the same thing.
        env = build_env(env_cls, env_config, max_turns=max_turns)
        dump_root = dump_override or self.dump_dir
        if dump_root:
            os.makedirs(dump_root, exist_ok=True)
        rid = rollout_id or f"{_now_tag()}-{uuid.uuid4().hex[:8]}"
        turn_limit = int(max_turns)
        metadata = dict(episode_metadata or {})
        # Recorded so resume and the summary can tell whose rollout this is.
        model = getattr(self.adapter, "model", None)
        env_config_dump = sanitize_for_json(env_config)

        # Built outside the try so a mid-episode failure still keeps the finished turns.
        harness, continuation = self._build_harness()
        client = ChatClient(self.adapter, self.chat_config, tokenizer=self.tokenizer,
                            processor=self.processor,
                            response_limit=self.response_length_per_turn,
                            **({} if self.tokens_per_image is None
                               else {"tokens_per_image": self.tokens_per_image}))
        client.continuation_limit = continuation
        adapted = _Recording(GymEnvAdapter(
            env, env_config.get("name", "env"), env_config,
            score_names=state_reward_names(env_config),
        ))
        outcome = error_info = None
        try:
            outcome = await run_episode(adapted, harness, client, seed=seed, max_turns=turn_limit)
        except Exception as e:  # noqa: BLE001 - recorded, never propagated
            error_info = {"error": repr(e), "error_type": type(e).__name__, "message": str(e)}
            logger.info("Rollout %s failed with %s: %s", rid, type(e).__name__, e)

        # Every conversation the harness opened; no_concat and compact open several.
        conversations = [client.messages(c.conversation_id) for c in client.conversations()]
        raw_responses = [client.raw_responses(c.conversation_id) for c in client.conversations()]
        messages = [m for conv in conversations for m in conv]
        assistant_texts = [_text_of(m) for m in messages if m.get("role") == "assistant"]
        infos = list(adapted.infos)
        dump_args = dict(dump_root=dump_root, conversations=conversations, raw_responses=raw_responses)

        try:
            if outcome is not None:
                # The seam's rewards are finalized (episode-mean aggregation), as in training.
                rewards = list(outcome.rewards)
                terminated = bool(outcome.terminated) and not adapted.env_error
                finish_reason = self._finish_reason(outcome, adapted, turn_limit)
                # Environment steps; a compaction summary is not a turn.
                n_turns = outcome.turns
            else:
                rewards = list(adapted.rewards)
                terminated, finish_reason, n_turns = False, "error", len(rewards)

            success = False
            if infos:
                key = next((k for k in self.success_keys if k in infos[-1]), None)
                success = bool(infos[-1][key]) if key else False
            if not success and terminated and rewards:
                success = rewards[-1] > self.success_threshold

            fields = {
                "rollout_id": rid,
                "seed": seed,
                "terminated": terminated,
                "finish_reason": finish_reason,
                "success": success,
                "cumulative_reward": float(sum(rewards)),
                "rewards": rewards,
                "num_turns": n_turns,
                "infos": infos if error_info is None else [*infos, error_info],
                "max_turns": turn_limit,
            }
            if error_info is not None:
                fields["error_details"] = error_info
            await self._dump(rid, messages, assistant_texts, adapted.images,
                             metrics={**fields, "env_config": env_config_dump, "model": model,
                                      **metadata},
                             **dump_args)
            return {**fields, "final_text": assistant_texts[-1] if assistant_texts else "",
                    "messages": messages, **metadata}
        except Exception as e:  # noqa: BLE001 - last resort: never propagate
            logger.info("Rollout %s failed with exception: %s", rid, repr(e))
            error = {"error": repr(e), "error_type": type(e).__name__, "message": str(e)}
            fields = {"seed": seed, "terminated": False, "finish_reason": "error",
                      "success": False, "cumulative_reward": 0.0, "rewards": [], "num_turns": 0,
                      "infos": [*infos, {"error": repr(e)}], "error_details": error,
                      "max_turns": turn_limit}
            try:
                await self._dump(rid, messages, assistant_texts, adapted.images,
                                 metrics={"rollout_id": rid, **fields, "env_config": env_config_dump,
                                          "model": model, **metadata},
                                 **dump_args)
            except Exception:  # noqa: BLE001
                pass
            return {"rollout_id": f"ERR-{uuid.uuid4().hex[:8]}", **fields, "final_text": "",
                    "messages": [], "error": repr(e), **metadata}
        # No env.close() here: run_episode closes it in its own finally.


def _text_of(message: dict) -> str:
    """The plain text of an API message, whatever content shape the adapter used."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if isinstance(p, dict))


class _Recording:
    """Wraps the env adapter to keep what ``run_episode`` merges away.

    ``EpisodeResult`` carries one merged ``info``; the summary needs one info per step
    (``summary._build_per_turn_with_turn0``), and the dump needs the frames.
    """

    def __init__(self, inner):
        self.inner = inner
        self.infos: list = []
        self.rewards: list = []
        self.images: list = []
        self.env_error = False

    async def reset(self, seed=None):
        message, info = await self.inner.reset(seed)
        self.infos.append(dict(info or {}))
        self.images.append(_images_of(message))
        return message, info

    async def system_prompt(self):
        return await self.inner.system_prompt()

    async def step(self, action, **kw):
        message, reward, terminated, truncated, info = await self.inner.step(action, **kw)
        self.rewards.append(reward if isinstance(reward, (int, float)) else sum(reward))
        self.infos.append(dict(info or {}))
        self.images.append(_images_of(message))
        if (info or {}).get("env_error"):
            self.env_error = True
        return message, reward, terminated, truncated, info

    async def close(self):
        await self.inner.close()


def _images_of(message: dict) -> list:
    return list((message or {}).get("images") or [])
