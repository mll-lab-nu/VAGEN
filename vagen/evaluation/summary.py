"""Evaluation result summarisation."""

from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

#: Endings that are episodes rather than failures. The one list that resume, the error
#: purge and the summary all key off.
NORMAL_FINISH_REASONS = {"done", "max_turns", "no_room"}

_SUCCESS_KEYS = ["success", "is_success", "solved"]


def _safe_jsonable(x: Any) -> Any:
    try:
        json.dumps(x)
        return x
    except Exception:
        return repr(x)


def _success_from_info(info: Dict[str, Any], success_keys: List[str]) -> bool:
    for k in success_keys:
        if k in info:
            try:
                return bool(info[k])
            except Exception:
                return False
    return False


def _build_per_turn_with_turn0(rewards: List[float], infos: List[Dict[str, Any]],
                               success_keys: List[str]) -> List[Dict[str, Any]]:
    """Turn 0 is the reset info (reward None), then one entry per step.

    When ``len(infos) == len(rewards) + 1``, infos[0] is the reset and step i uses
    infos[i+1]; otherwise step i uses infos[i].
    """
    per_turn: List[Dict[str, Any]] = []
    if infos:
        per_turn.append({"turn": 0, "reward": None,
                         "success": _success_from_info(infos[0], success_keys),
                         "info": _safe_jsonable(infos[0])})
    offset = 1 if len(infos) == len(rewards) + 1 else 0
    for i, rew in enumerate(rewards):
        info_i = infos[i + offset] if i + offset < len(infos) else {}
        per_turn.append({"turn": i + 1, "reward": float(rew),
                         "success": _success_from_info(info_i, success_keys),
                         "info": _safe_jsonable(info_i)})
    return per_turn


def _episode(m: Dict[str, Any], rollout_id: str, success_keys: List[str]) -> Dict[str, Any]:
    ep = {
        "rollout_id": rollout_id,
        "seed": m.get("seed"),
        "num_turns": int(m.get("num_turns") or 0),
        "terminated": bool(m.get("terminated") or False),
        "finish_reason": m.get("finish_reason"),
        "success": bool(m.get("success") or False),
        "cumulative_reward": float(m.get("cumulative_reward") or 0.0),
        "per_turn": _build_per_turn_with_turn0(m.get("rewards") or [], m.get("infos") or [],
                                               success_keys),
    }
    if m.get("error_details") is not None:
        ep["error_details"] = _safe_jsonable(m.get("error_details"))
    for key in ("tag_id", "env_name", "split"):
        if m.get(key) is not None:
            ep[key] = m[key]
    if m.get("max_turns") is not None:
        try:
            ep["max_turns"] = int(m["max_turns"])
        except (TypeError, ValueError):
            pass
    return ep


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(episodes: List[Dict[str, Any]], created_at: str) -> Dict[str, Any]:
    return {
        "created_at": created_at,
        "n_episodes": len(episodes),
        "success_rate": _mean([e["success"] for e in episodes]),
        "avg_cumulative_reward": _mean([e["cumulative_reward"] for e in episodes]),
        "avg_turns": _mean([e["num_turns"] for e in episodes]),
        "error_rollouts": [e["rollout_id"] for e in episodes
                           if e["finish_reason"] not in NORMAL_FINISH_REASONS],
        "episodes": episodes,
    }


def write_rollouts_summary_from_dump(
    dump_dir: str,
    filename: str = "summary.json",
    success_keys: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> str:
    """Write ``dump_dir/filename`` from every ``*/metrics.json`` under ``dump_dir``.

    ``model`` keeps only that model's rollouts, since one directory can hold several
    checkpoints'; ``None`` takes whatever is there.
    """
    success_keys = success_keys or _SUCCESS_KEYS
    root = Path(dump_dir)
    root.mkdir(parents=True, exist_ok=True)

    episodes: List[Dict[str, Any]] = []
    for run_dir in root.iterdir():
        metrics_path = run_dir / "metrics.json"
        if not run_dir.is_dir() or not metrics_path.exists():
            continue
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if model is not None and str(m.get("model") or "") != str(model):
            continue
        episodes.append(_episode(m, m.get("rollout_id") or run_dir.name, success_keys))

    created_at = dt.datetime.now().isoformat()
    summary = _aggregate(episodes, created_at)
    by_tag: Dict[Any, List[Dict[str, Any]]] = {}
    for ep in episodes:
        if "tag_id" in ep:
            by_tag.setdefault(ep["tag_id"], []).append(ep)
    if by_tag:
        summary["per_tag"] = {}
        for tag_id, eps in by_tag.items():
            tag_summary = _aggregate(eps, created_at)
            tag_summary["error_rollouts"] = sorted(set(tag_summary["error_rollouts"]))
            summary["per_tag"][f"tag_{tag_id}"] = tag_summary

    out_path = str(root / filename)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return out_path
