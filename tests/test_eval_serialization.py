"""A back-reference in a response or an info field must not lose the rollout."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from vagen.evaluation.serialization import sanitize_for_json
from vagen.evaluation.workflow import GenericVisionInferenceWorkflow


@pytest.mark.asyncio
async def test_dump_keeps_metrics_and_reused_response_with_a_back_reference(tmp_path):
    workflow = GenericVisionInferenceWorkflow(adapter=None, dump_dir=str(tmp_path))
    response = SimpleNamespace(content="answer")
    response.metadata = {"owner": response}
    await workflow._dump("run", [], [], [], metrics={"success": True},
                         raw_responses=[[response, response]])

    run = tmp_path / "run"
    expected = {"content": "answer", "metadata": {"owner": "not jsonable"}}
    assert json.loads((run / "raw_responses.json").read_text()) == [[expected, expected]]
    assert json.loads((run / "metrics.json").read_text())["success"] is True
    assert response.metadata["owner"] is response


def test_object_array_cycle_does_not_drop_other_elements():
    array = np.empty(2, dtype=object)
    array[0], array[1] = array, np.int64(7)
    assert sanitize_for_json(array) == ["not jsonable", 7]


def test_numpy_scalar_whose_item_is_still_a_numpy_scalar():
    values = [np.longdouble("1.25"), np.longdouble("inf")]
    assert sanitize_for_json(values) == [1.25, "not jsonable"]


def test_shared_container_remains_visible_on_each_path():
    values = {1: [np.float32(1.5)]}
    values["cycle"] = values
    expected = {"1": [1.5], "cycle": "not jsonable"}
    assert sanitize_for_json([values, values]) == [expected, expected]
