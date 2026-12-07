"""Score predicted spatial relations against environment ground truth.

The agent describes where things are in natural language; a judge turns that into a list
of ``{"object_id", "vertical_relation", "horizontal_relation"}`` items, and this scores
that list against what the environment actually contained.

Items are matched optimally rather than positionally: two boxes described in the other
order are the same description, and a greedy left-to-right pairing would penalise it.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

import numpy as np

Item = dict


def exact_relation_match(pred: Item, gold: Item) -> float:
    """1.0 when both relations agree, 0.5 when one does, 0.0 otherwise.

    Partial credit is deliberate: getting "the box is below me" right while missing the
    column is more than nothing, and an all-or-nothing score would make the reward
    almost binary at the item level.
    """
    got = 0
    for axis in ("vertical_relation", "horizontal_relation"):
        p, g = pred.get(axis), gold.get(axis)
        got += 1 if p is not None and p == g else 0
    return got / 2.0


def f1(
    predicted: Iterable[Item],
    gold: Iterable[Item],
    similarity: Callable[[Item, Item], float] = exact_relation_match,
) -> float:
    """F1 over an optimal one-to-one matching of predicted items to gold items.

    Both empty counts as a perfect description -- there was nothing to say and nothing
    was said -- rather than as a failure.
    """
    predicted, gold = list(predicted), list(gold)
    if not predicted and not gold:
        return 1.0
    if not predicted or not gold:
        return 0.0

    matched = _max_matching_score(predicted, gold, similarity)
    precision = matched / len(predicted)
    recall = matched / len(gold)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _max_matching_score(predicted, gold, similarity) -> float:
    """Total similarity of the best one-to-one pairing."""
    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        scores = np.array([[similarity(p, g) for g in gold] for p in predicted])
        rows, cols = linear_sum_assignment(-scores)
        return float(scores[rows, cols].sum())
    except ImportError:  # pragma: no cover - scipy is a hard dependency of verl
        # Greedy fallback: worse matchings, never a crash mid-rollout.
        remaining, total = list(range(len(gold))), 0.0
        for p in predicted:
            if not remaining:
                break
            best = max(remaining, key=lambda j: similarity(p, gold[j]))
            total += similarity(p, gold[best])
            remaining.remove(best)
        return total


def grouped_f1(predicted: Iterable[Item], gold: Iterable[Item], weights: dict[str, float]) -> float:
    """Weighted mean of the per-object-type F1 scores.

    Scored per type rather than over one pooled list so that describing five boxes
    perfectly cannot compensate for missing the single target -- the two carry different
    amounts of information about the task.

    ★ A type absent from both the description and the scene is left out of the mean
    rather than scored 1.0. Counting it would pay the agent for staying silent about
    things that were never there, which is free credit available in any scene missing an
    object type. Hallucinating one still costs, since the type is then present in the
    description.
    """
    predicted, gold = list(predicted), list(gold)

    scored, total = 0.0, 0.0
    for object_id, weight in weights.items():
        p = [i for i in predicted if i.get("object_id") == object_id]
        g = [i for i in gold if i.get("object_id") == object_id]
        if not p and not g:
            continue
        scored += weight * f1(p, g)
        total += weight

    # Nothing to describe and nothing described: a correct, if empty, account.
    return scored / total if total else 1.0


RELATION_AXES = ("vertical_relation", "horizontal_relation")


def changed_relations(before: Iterable[Item], after: Iterable[Item]) -> list[Item]:
    """The items of ``after`` whose relation differs from ``before``, carrying only the
    changed axes (listed under ``"axes"``). Objects are paired by type and listing order."""
    before, after = list(before), list(after)
    out: list[Item] = []
    for object_id in dict.fromkeys(i.get("object_id") for i in after):
        b = [i for i in before if i.get("object_id") == object_id]
        a = [i for i in after if i.get("object_id") == object_id]
        for old, new in zip(b, a):
            axes = tuple(ax for ax in RELATION_AXES if old.get(ax) != new.get(ax))
            if axes:
                out.append({"object_id": object_id, "axes": axes,
                            **{ax: new.get(ax) for ax in axes}})
    return out


def changed_axes_match(pred: Item, gold: Item) -> float:
    """Fraction of the gold item's changed axes the prediction states correctly."""
    axes = gold.get("axes") or ()
    if not axes:
        return 0.0
    return sum(1 for ax in axes if pred.get(ax) is not None and pred.get(ax) == gold.get(ax)) / len(axes)


def change_f1(
    predicted: Iterable[Item],
    before: Iterable[Item],
    after: Iterable[Item],
    weights: dict[str, float],
) -> float:
    """Grouped F1 scored only on the relations the transition changed.

    Object types with no changed relation are left out. When nothing changed there is
    nothing to predict and the score is 0.0.
    """
    predicted = list(predicted)
    gold = changed_relations(before, after)
    scored, total = 0.0, 0.0
    for object_id, weight in weights.items():
        g = [i for i in gold if i.get("object_id") == object_id]
        if not g:
            continue
        p = [i for i in predicted if i.get("object_id") == object_id]
        scored += weight * f1(p, g, changed_axes_match)
        total += weight
    return scored / total if total else 0.0


# --- Shared pieces of the player-relative relation vocabulary (Sokoban, FrozenLake). ---

VERTICAL = {-1: "above", 0: "same", 1: "below"}
HORIZONTAL = {-1: "left", 0: "same", 1: "right"}
_VERTICAL_PHRASES = (("above", "above"), ("below", "below"), ("same row", "same"))
_HORIZONTAL_PHRASES = (("left", "left"), ("right", "right"), ("same column", "same"))


def relative_relations(player: tuple[int, int], objects) -> list[Item]:
    """Relation items for ``(object_id, [(row, col), ...])`` pairs, relative to ``player``."""
    row, col = player
    return [
        {
            "object_id": object_id,
            "vertical_relation": VERTICAL[int(np.sign(r - row))],
            "horizontal_relation": HORIZONTAL[int(np.sign(c - col))],
        }
        for object_id, positions in objects
        for r, c in positions
    ]


def _one_relation(clause: str, vocabulary) -> str | None:
    found = {value for phrase, value in vocabulary if phrase in clause}
    return next(iter(found)) if len(found) == 1 else None


def closed_vocab_relations(text: str, object_clause: re.Pattern) -> list[Item]:
    """Parse a closed-vocabulary relation sentence; ``object_clause`` yields ``object``/``clause``.

    Missing objects or axes stay missing (and lose F1 credit); nothing outside the printed
    relation vocabulary is guessed.
    """
    lowered = re.sub(r"\s+", " ", text).strip().lower()
    return [
        {
            "object_id": m.group("object"),
            "vertical_relation": _one_relation(m.group("clause"), _VERTICAL_PHRASES),
            "horizontal_relation": _one_relation(m.group("clause"), _HORIZONTAL_PHRASES),
        }
        for m in object_clause.finditer(lowered)
    ]


def relation_judge_prompt(object_ids: str) -> str:
    """Judge prompt asking for player-relative relation items; ``object_ids`` describes the ids."""
    return f"""Extract the spatial relations described below into JSON.

Output a JSON array. One object per thing mentioned, with exactly these keys:
  "object_id"           {object_ids}
  "vertical_relation"   "above", "below", "same", or null if not stated.
  "horizontal_relation" "left", "right", "same", or null if not stated.

Relations are relative to the player. Describe only what the text states; do not infer.
If nothing mappable is described, output [].

Text:
{{content}}

JSON:"""
