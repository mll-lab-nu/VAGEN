from __future__ import annotations
import asyncio
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from PIL import Image
from vagen.evaluation.backends._common.base import EvaluationBackend


@dataclass
class ThrottleRetryPolicy:
    """Concurrency gate and retry backoff."""
    max_concurrency: int = 2
    max_retries: int = 6
    min_backoff: float = 0.5
    max_backoff: float = 8.0
    shared_gate: Optional[asyncio.Semaphore] = None


def _get_status_code(exc: BaseException) -> Optional[int]:
    """HTTP status from the exception (``status_code``, ``code``, or its ``response``)."""
    for code in (getattr(exc, "status_code", None), getattr(exc, "code", None),
                 getattr(getattr(exc, "response", None), "status_code", None)):
        if isinstance(code, int):
            return code
    return None


def _get_retry_after_seconds(exc: BaseException) -> Optional[float]:
    """Retry delay from a ``Retry-After`` header, or from the message (Gemini: "retry in 7.7s")."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers:
        ra = headers.get("retry-after") or headers.get("Retry-After")
        if ra is not None:
            try:
                return float(ra)
            except (TypeError, ValueError):
                pass
    match = re.search(r"retry in ([\d.]+)s", str(exc), re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass
    return None


def _is_non_retryable(exc: BaseException) -> bool:
    """Whether this error will fail again however many times it is sent.

    The status code decides whenever there is one: a 5xx whose body says "invalid" is still
    a server error. The wording is consulted only when there is no code.
    """
    # A bug in our own code fails identically every time.
    if isinstance(exc, (TypeError, NameError, ImportError)):
        return True
    code = _get_status_code(exc)
    if code is not None:
        # 4xx is the client's fault, except 408 (timeout) and 429 (wait and retry).
        return 400 <= code < 500 and code not in (408, 429)
    name = exc.__class__.__name__.lower()
    msg = str(exc).lower()
    hints = ("authentication", "api key", "permission", "not found", "bad request",
             "invalid_api_key", "invalid api key")
    return any(h in name or h in msg for h in hints)


def _is_retryable(exc: BaseException) -> bool:
    """Retry anything not clearly permanent.

    Deliberately not a whitelist of codes: 520/522/524 (Cloudflare) and 529 (Anthropic
    overloaded) are routine and transient, and a whitelist that misses them scores the
    episode as a task failure after one call.
    """
    return not _is_non_retryable(exc)


class ThrottledAdapter(EvaluationBackend):
    """Wraps any backend with a concurrency gate and retry backoff."""

    def __init__(self, inner: EvaluationBackend, policy: Optional[ThrottleRetryPolicy] = None):
        self.inner = inner
        self.policy = policy or ThrottleRetryPolicy()
        self._gate = self.policy.shared_gate or asyncio.BoundedSemaphore(self.policy.max_concurrency)

    def format_system(self, text: str, images: List[Image.Image]) -> Dict[str, Any]:
        return self.inner.format_system(text, images)

    def format_user_turn(self, text: str, images: List[Image.Image]) -> Dict[str, Any]:
        return self.inner.format_user_turn(text, images)

    def format_assistant_turn(self, text: str) -> Dict[str, Any]:
        return self.inner.format_assistant_turn(text)

    @property
    def model(self) -> Any:
        return getattr(self.inner, "model", None)

    @property
    def last_raw(self) -> Any:
        """The inner adapter's last raw API response (see OpenRouterAdapter.last_raw)."""
        return getattr(self.inner, "last_raw", None)

    async def acompletion(self, messages: List[Dict[str, Any]], **chat_config: Any) -> str:
        attempt = 0
        while True:
            try:
                async with self._gate:
                    return await self.inner.acompletion(messages, **chat_config)
            except Exception as e:
                # The adapter may decide (True/False); None defers to the default policy.
                hook = getattr(self.inner, "is_retryable_error", None)
                decision = hook(e) if hook else None
                if not (decision if decision is not None else _is_retryable(e)):
                    raise
                attempt += 1
                if attempt > self.policy.max_retries:
                    raise
                await asyncio.sleep(self._compute_backoff(attempt, _get_retry_after_seconds(e)))

    def _compute_backoff(self, attempt: int, retry_after: Optional[float]) -> float:
        p = self.policy
        if retry_after is not None:
            return max(p.min_backoff, min(p.max_backoff, retry_after))
        base = min(p.max_backoff, p.min_backoff * 2.0 ** (attempt - 1))
        return base * (1 + 0.25 * random.random())
