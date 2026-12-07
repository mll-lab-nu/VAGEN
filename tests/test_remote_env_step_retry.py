"""A remote step is retried only when it provably never reached the env.

A step whose response was lost may already have been applied; retrying it applies the
action twice and the trajectory silently stops matching the environment.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from vagen.envs._common.remote.multipart_codec import decode_multipart, encode_multipart
from vagen.envs.remote.remote_env import GymImageEnvClient, SessionLostError, StepOutcomeUnknown


def _client(first_failure):
    """A client whose server applies every request it runs, failing the first one as told."""
    requests, applied = [], []

    def handler(request):
        data, _ = decode_multipart(request.headers["content-type"], request.content)
        requests.append(data["method"])
        first = len(requests) == 1
        if first and first_failure == "busy":
            return httpx.Response(503)
        if first and first_failure == "connect":
            raise httpx.ConnectError("refused", request=request)
        applied.append(data["method"])
        if first and first_failure == "read_timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if first and first_failure == "server_error":
            return httpx.Response(500)
        if first and first_failure == "not_found":
            return httpx.Response(404)
        boundary, body = encode_multipart({"obs": "ok", "reward": 0.0, "done": False, "info": {}})
        return httpx.Response(
            200, content=body, headers={"content-type": f'multipart/mixed; boundary="{boundary}"'}
        )

    env = GymImageEnvClient({"base_urls": "http://env", "backoff": 0.0, "log_retries": False})
    env._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    env._session_id = "s"
    return env, applied


@pytest.mark.parametrize("failure", ["read_timeout", "server_error"])
def test_a_step_that_may_have_run_is_not_retried(failure):
    env, applied = _client(failure)
    with pytest.raises(StepOutcomeUnknown):
        asyncio.run(env.step("Right"))
    assert applied == ["step"]


@pytest.mark.parametrize("failure", ["busy", "connect"])
def test_a_step_that_never_ran_is_retried(failure):
    env, applied = _client(failure)
    obs, *_ = asyncio.run(env.step("Right"))
    assert obs["obs_str"] == "ok"
    assert applied == ["step"]


def test_a_lost_session_is_still_reported_as_such():
    env, _ = _client("not_found")
    with pytest.raises(SessionLostError):
        asyncio.run(env.step("Right"))


def test_an_idempotent_call_is_still_retried():
    env, applied = _client("read_timeout")
    asyncio.run(env.reset(seed=0))
    assert applied == ["reset", "reset"]
