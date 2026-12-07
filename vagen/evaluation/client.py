"""Rollout ``InferenceClient`` over a hosted chat endpoint.

Evaluation runs the same episode loop and harnesses as training; this is its backend. It
differs from ``VerlClient`` in two ways:

**Messages, not token ids.** ``encode`` records the rendered API messages against the
active conversation and ``generate`` sends them; the "token ids" it returns are only the
right length, for budgeting.

**Sizes are measured when they can be.** With a processor (loaded from the eval config's
``tokenizer``, or the backend model id) text and frames are priced exactly as training
does. Otherwise it estimates: 4 characters a token, ``tokens_per_image`` a frame -- and
since the same numbers drive the compaction trigger and the observation ceiling, a bad
estimate makes ``compact`` misfire.
"""

from __future__ import annotations

import logging

from vagen.rollout import BackendOutput, InferenceClient
from vagen.rollout.client import IMAGE_PLACEHOLDER

logger = logging.getLogger(__name__)

#: Characters per token when no tokenizer is available.
CHARS_PER_TOKEN = 4

#: What one image costs when no processor can price it. Errs high (a 96x96 sokoban frame is
#: 96 tokens under Qwen2.5-VL), since under-counting overflows the real context. It also
#: feeds the compaction trigger, so set `tokens_per_image` to the real frame cost.
DEFAULT_TOKENS_PER_IMAGE = 800


class ChatClient(InferenceClient):
    """Talks to a hosted endpoint through an ``EvaluationBackend``.

    One per episode: ``generate`` appends the reply to the active conversation after
    awaiting, so a shared client would mix concurrent episodes.
    """

    #: An empty chat reply is a refusal or filter, not an interruption; re-asking just pays again.
    empty_generation_retries = 0

    def __init__(self, adapter, chat_config: dict | None = None, tokenizer=None,
                 response_limit: int | None = None,
                 tokens_per_image: int = DEFAULT_TOKENS_PER_IMAGE,
                 processor=None):
        super().__init__()
        self.adapter = adapter
        self.chat_config = dict(chat_config or {})
        #: response_length_per_turn. The harness asks for the room it has left, which on
        #: the first turn is the whole region -- so without this clamp a turn could spend
        #: the entire episode's budget. VerlClient does the same.
        self.response_limit = response_limit
        #: Optional. Present, sizes are exact; absent, they are estimated from characters.
        self.tokenizer = tokenizer
        #: Optional, and better: a processor prices frames too, which a tokenizer cannot.
        self.processor = processor
        self.tokens_per_image = tokens_per_image
        self._active: str | None = None
        #: conversation id -> the API messages sent so far. The harness decides *which*
        #: messages a call carries; this only remembers what they rendered to.
        self._api_messages: dict[str, list[dict]] = {}
        #: conversation id -> the adapter's raw API response for each assistant turn, in order
        self._raw_responses: dict[str, list] = {}

    # ------------------------------------------------------------------ bookkeeping
    def _open(self, conversation_id: str | None) -> str:
        resolved = super()._open(conversation_id)
        self._active = resolved
        return resolved

    def messages(self, conversation_id: str) -> list[dict]:
        """What was actually sent, for the transcript dump."""
        return list(self._api_messages.get(conversation_id) or [])

    def raw_responses(self, conversation_id: str) -> list:
        """Raw API responses of every assistant turn of one conversation (see generate)."""
        return list(self._raw_responses.get(conversation_id) or [])

    # ------------------------------------------------------------------ encoding
    def encode(self, messages: list[dict]) -> list[int]:
        """Render to API messages, record them, and report their size.

        The return value is a list of the right *length* rather than real ids: nothing in
        the evaluation path consumes evaluation token ids -- there is no row to train --
        and the harness only ever asks how long a conversation is.
        """
        rendered, size = self._render(messages)
        if self._active is not None:
            self._api_messages.setdefault(self._active, []).extend(rendered)
        return [0] * size

    def render(self, messages: list[dict]):
        """Size these messages without recording them. See ``InferenceClient.measure``:
        asking how big an observation is must not also send it."""
        _, size = self._render(messages)
        return [0] * size

    def _render(self, messages: list[dict]) -> tuple[list[dict], int]:
        rendered, size = [], 0
        for m in messages:
            text, images = _text_and_images(m)
            role = m.get("role", "user")
            if role == "system":
                api = self.adapter.format_system(text, images)
            elif role == "assistant":
                api = self.adapter.format_assistant_turn(text)
            else:
                api = self.adapter.format_user_turn(text, images)
            rendered.append(api)
            size += self._size(text, images)
        return rendered, size

    def _size(self, text: str, images: list) -> int:
        if self.processor is not None:
            # Exactly what training measures: the processor expands each placeholder into
            # however many tokens that frame really costs at this resolution.
            try:
                expanded = text.replace(
                    IMAGE_PLACEHOLDER, "<|vision_start|><|image_pad|><|vision_end|>")
                out = self.processor(text=[expanded], images=list(images) or None,
                                     return_tensors="pt")
                return int(out["input_ids"].shape[-1])
            except Exception:   # noqa: BLE001 - a processor that cannot render this
                pass            # falls through to the estimate rather than killing the run
        if self.tokenizer is not None:
            n = len(self.tokenizer.encode(text))
        else:
            n = -(-len(text) // CHARS_PER_TOKEN)
        return n + len(images) * self.tokens_per_image

    # ------------------------------------------------------------------ generation
    async def generate(self, prompt_ids: list[int], **kwargs) -> BackendOutput:
        """Send the conversation as messages. ``prompt_ids`` is the length, not the input.

        ``max_tokens`` follows the harness's per-call limit when it set one, so that
        ``response_length_per_turn`` means the same thing under evaluation as it does in
        training instead of being whatever the yaml's chat_config happened to say.
        """
        del prompt_ids
        params = dict(self.chat_config)
        params.update(kwargs.pop("sampling_params", {}) or {})
        limit = params.pop("max_new_tokens", None)
        for candidate in (self.response_limit, params.get("max_tokens")):
            if candidate:
                limit = min(limit, candidate) if limit else candidate
        if limit:
            params["max_tokens"] = limit

        messages = self._api_messages.get(self._active) or []
        try:
            text = await self.adapter.acompletion(messages, **params)
        except Exception as exc:
            # A call that failed after the endpoint answered (e.g. an exhausted output
            # budget) still has a response worth keeping in raw_responses.json.
            raw = getattr(exc, "raw_response", None)
            if self._active is not None and raw is not None:
                self._raw_responses.setdefault(self._active, []).append(raw)
            raise
        text = text if isinstance(text, str) else ""
        # Recorded so the transcript shows the exchange and not just what we sent.
        if self._active is not None and text:
            self._api_messages[self._active].append(self.adapter.format_assistant_turn(text))
        # The raw response (content + hidden-reasoning fields + usage) for the dump; kept
        # even when the content was empty so raw_responses.json lines up with the calls made.
        if self._active is not None:
            self._raw_responses.setdefault(self._active, []).append(getattr(self.adapter, "last_raw", None))
        return BackendOutput(text=text, token_ids=[0] * self._size(text, []))


def _text_and_images(message: dict) -> tuple[str, list]:
    """Split one harness message into the pair the adapter formats from."""
    images = list(message.get("images") or [])
    content = message.get("content", "")
    if isinstance(content, str):
        return content, images
    parts = []
    for part in content:
        if part.get("type") == "text":
            parts.append(part.get("text", ""))
        elif part.get("type") == "image":
            parts.append(IMAGE_PLACEHOLDER)
    return "".join(parts), images
