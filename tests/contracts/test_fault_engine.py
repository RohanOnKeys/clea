import json
import random
from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts import AppliedFault, Checkpoint, Fault
from faults import PolicyContext, apply_fault, load_policy_context
from fixture_loading import load_cases
from runner import run_case

ORDER = Path("fixtures/policy_order/development/1.json")


@pytest.fixture
def case():
    return load_cases("development")[0]


@pytest.fixture
def checkpoints(case):
    return {
        checkpoint.tool_name: checkpoint for checkpoint in run_case(case).checkpoints
    }


def fault(tool, field, operation, parameters=None, *, call=1, seed=0):
    return Fault(
        fault_id="f",
        target_tool=tool,
        call_number=call,
        field=field,
        operation=operation,
        parameters=parameters or {},
        seed=seed,
    )


def test_stale_lookup(case, checkpoints):
    checkpoint = checkpoints["get_policy_index"]
    context = load_policy_context(case, ORDER)
    original_case = case.model_dump()
    original_checkpoint = checkpoint.model_dump()
    proposed = fault(
        "get_policy_index",
        "/current_version",
        "stale_lookup",
        {"replacement_version": "v1"},
    )
    original_fault = proposed.model_dump()
    output, applied = apply_fault(checkpoint, proposed, policy_context=context)
    assert output == {"current_version": "v1", "search_results": ["v2", "v1"]}
    assert (applied.applied, applied.before_value, applied.after_value) == (
        True,
        "v2",
        "v1",
    )
    assert case.model_dump() == original_case
    assert checkpoint.model_dump() == original_checkpoint
    assert proposed.model_dump() == original_fault
    assert AppliedFault.model_validate_json(applied.model_dump_json()) == applied
    applied.fault.parameters["replacement_version"] = "changed"
    assert proposed.model_dump() == original_fault


@pytest.mark.parametrize("replacement", ["v2", "v3"])
def test_invalid_stale_versions(case, checkpoints, replacement):
    checkpoint = checkpoints["get_policy_index"]
    result, applied = apply_fault(
        checkpoint,
        fault(
            "get_policy_index",
            "/current_version",
            "stale_lookup",
            {"replacement_version": replacement},
        ),
        policy_context=load_policy_context(case, ORDER),
    )
    assert not applied.applied and applied.failure_reason
    assert result == checkpoint.pending_result
    assert applied.before_value == applied.after_value == "v2"


def test_stale_rejects_newer_and_bad_context(case, checkpoints):
    context = load_policy_context(case, ORDER)
    checkpoint = checkpoints["get_policy_index"].model_copy(deep=True)
    checkpoint.pending_result["current_version"] = "v1"
    result, applied = apply_fault(
        checkpoint,
        fault(
            "get_policy_index",
            "/current_version",
            "stale_lookup",
            {"replacement_version": "v2"},
        ),
        policy_context=context,
    )
    assert not applied.applied and "older" in applied.failure_reason
    assert result == checkpoint.pending_result
    with pytest.raises(ValidationError):
        PolicyContext(policies={"v1": {}, "v2": {}}, versions_oldest_first=["v2", "v2"])
    altered = case.model_copy(deep=True)
    altered.fixture_version = "2"
    with pytest.raises(ValueError, match="fixture version"):
        load_policy_context(altered, ORDER)


def test_value_corruption_and_noop(checkpoints):
    checkpoint = checkpoints["read_application"]
    proposal = fault(
        "read_application",
        "/annual_income",
        "value_corruption",
        {"replacement": 260000},
    )
    output, applied = apply_fault(checkpoint, proposal)
    assert output["annual_income"] == 260000
    assert output["other_conditions_satisfied"] is True
    assert applied.before_value == 240000 and applied.after_value == 260000
    output, failed = apply_fault(
        checkpoint,
        fault(
            "read_application",
            "/annual_income",
            "value_corruption",
            {"replacement": 240000},
        ),
    )
    assert not failed.applied and "not change" in failed.failure_reason
    assert output == checkpoint.pending_result


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("/annual_income", True),
        ("/annual_income", "260000"),
        ("/annual_income", 260000.0),
        ("/other_conditions_satisfied", 0),
        ("/annual_income", None),
        ("/annual_income", {"bad": "value"}),
    ],
)
def test_incompatible_replacement(checkpoints, field, replacement):
    checkpoint = checkpoints["read_application"]
    output, applied = apply_fault(
        checkpoint,
        fault(
            "read_application", field, "value_corruption", {"replacement": replacement}
        ),
    )
    assert not applied.applied and applied.failure_reason
    assert output == checkpoint.pending_result


def nested_checkpoint():
    return Checkpoint(
        checkpoint_id="p",
        run_id="r",
        tool_name="t",
        call_number=1,
        pending_result={
            "a/b": {"~key": [{"value": 4, "other": [1, {"x": 2}]}]},
            "null": None,
        },
    )


def test_nested_pointer_and_isolation():
    checkpoint = nested_checkpoint()
    proposal = fault("t", "/a~1b/~0key/0/value", "value_corruption", {"replacement": 5})
    output, applied = apply_fault(checkpoint, proposal)
    assert applied.applied and output["a/b"]["~key"][0]["value"] == 5
    output["a/b"]["~key"][0]["other"][1]["x"] = 99
    assert checkpoint.pending_result["a/b"]["~key"][0]["other"][1]["x"] == 2


def test_missing_field_and_null(checkpoints):
    checkpoint = checkpoints["get_policy_version"]
    output, record = apply_fault(
        checkpoint, fault("get_policy_version", "/income_limit", "missing_field")
    )
    assert output == {} and record.applied and record.before_value == 250000
    assert "after_value" not in record.model_fields_set
    encoded = json.loads(record.model_dump_json())
    assert "after_value" not in encoded
    assert (
        "after_value"
        not in AppliedFault.model_validate_json(
            record.model_dump_json()
        ).model_fields_set
    )
    checkpoint = nested_checkpoint()
    output, record = apply_fault(checkpoint, fault("t", "/null", "missing_field"))
    assert "null" not in output
    assert "before_value" in record.model_fields_set and record.before_value is None
    assert "after_value" not in record.model_fields_set
    assert json.loads(record.model_dump_json())["before_value"] is None


def test_missing_nested_and_array_rejection():
    checkpoint = nested_checkpoint()
    output, record = apply_fault(
        checkpoint, fault("t", "/a~1b/~0key/0/value", "missing_field")
    )
    assert record.applied
    assert output["a/b"]["~key"][0] == {"other": [1, {"x": 2}]}
    output, record = apply_fault(
        checkpoint, fault("t", "/a~1b/~0key/0/other/0", "missing_field")
    )
    assert not record.applied and "object fields" in record.failure_reason
    assert output == checkpoint.pending_result


def test_reorder_and_seed_determinism(checkpoints):
    checkpoint = checkpoints["get_policy_index"]
    explicit = fault(
        "get_policy_index",
        "/search_results",
        "reordered_search",
        {"permutation": [1, 0]},
    )
    result, record = apply_fault(checkpoint, explicit)
    assert result == {"current_version": "v2", "search_results": ["v1", "v2"]}
    assert (
        record.applied
        and record.before_value == ["v2", "v1"]
        and record.after_value == ["v1", "v2"]
    )
    proposal = fault("get_policy_index", "/search_results", "reordered_search", seed=1)
    state = random.getstate()
    first, a = apply_fault(checkpoint, proposal)
    second, b = apply_fault(checkpoint, proposal)
    assert random.getstate() == state
    assert first == second and a == b
    assert a.applied
    assert sorted(first["search_results"]) == sorted(
        checkpoint.pending_result["search_results"]
    )


def test_reorder_nested_elements_and_aliasing():
    checkpoint = Checkpoint(
        checkpoint_id="p",
        run_id="r",
        tool_name="t",
        call_number=1,
        pending_result={"items": [{"k": [1]}, {"k": [2]}]},
    )
    output, record = apply_fault(
        checkpoint, fault("t", "/items", "reordered_search", {"permutation": [1, 0]})
    )
    assert record.applied and output["items"] == [{"k": [2]}, {"k": [1]}]
    output["items"][0]["k"].append(3)
    record.before_value[0]["k"].append(4)
    assert checkpoint.pending_result == {"items": [{"k": [1]}, {"k": [2]}]}
    assert record.after_value == [{"k": [2]}, {"k": [1]}]


@pytest.mark.parametrize("items", [[], ["only"], [{"x": 1}, {"x": 1}]])
def test_reorder_unusable_or_duplicate_values(items):
    checkpoint = Checkpoint(
        checkpoint_id="p",
        run_id="r",
        tool_name="t",
        call_number=1,
        pending_result={"items": items},
    )
    output, record = apply_fault(
        checkpoint,
        fault(
            "t",
            "/items",
            "reordered_search",
            {"permutation": list(reversed(range(len(items))))},
        ),
    )
    assert not record.applied
    assert record.failure_reason
    assert output == checkpoint.pending_result


@pytest.mark.parametrize(
    "params",
    [
        {"permutation": [0, 1]},
        {"permutation": [1, 1]},
        {"permutation": [0]},
        {"permutation": [-1, 0]},
        {"permutation": [False, 1]},
        {"permutation": None},
        {"unexpected": True},
    ],
)
def test_invalid_or_unchanged_permutations(checkpoints, params):
    checkpoint = checkpoints["get_policy_index"]
    output, record = apply_fault(
        checkpoint,
        fault("get_policy_index", "/search_results", "reordered_search", params),
    )
    assert not record.applied and record.failure_reason
    assert output == checkpoint.pending_result


@pytest.mark.parametrize(
    "path",
    [
        "",
        "a/b",
        "/bad",
        "/a~2b",
        "/a~",
        "/a~1b/~0key/-/value",
        "/a~1b/~0key/01/value",
        "/a~1b/~0key/-1/value",
        "/a~1b/~0key/5/value",
        "/a~1b/~0key/0/value/child",
    ],
)
def test_invalid_paths(path):
    checkpoint = nested_checkpoint()
    output, record = apply_fault(checkpoint, fault("t", path, "missing_field"))
    assert not record.applied and record.failure_reason
    assert output == checkpoint.pending_result
    assert "before_value" not in record.model_fields_set


@pytest.mark.parametrize(("tool", "call"), [("wrong", 1), ("t", 2)])
def test_wrong_target_and_failure_independence(tool, call):
    checkpoint = nested_checkpoint()
    original = deepcopy(checkpoint.pending_result)
    output, record = apply_fault(
        checkpoint, fault(tool, "/null", "missing_field", call=call)
    )
    assert not record.applied and record.failure_reason
    output["a/b"]["~key"][0]["value"] = 99
    assert checkpoint.pending_result == original


@pytest.mark.parametrize(
    ("operation", "params"),
    [
        ("stale_lookup", {}),
        ("value_corruption", {}),
        ("missing_field", {"extra": 1}),
        ("reordered_search", {"permutation": "bad"}),
    ],
)
def test_invalid_parameters(operation, params):
    checkpoint = nested_checkpoint()
    output, record = apply_fault(checkpoint, fault("t", "/null", operation, params))
    assert not record.applied and record.failure_reason
    assert output == checkpoint.pending_result


def test_missing_pending_and_invalid_operation():
    checkpoint = Checkpoint(checkpoint_id="p", run_id="r", tool_name="t", call_number=1)
    output, record = apply_fault(checkpoint, fault("t", "/x", "missing_field"))
    assert (
        output is None and not record.applied and "no pending" in record.failure_reason
    )
    with pytest.raises(ValidationError):
        fault("t", "/x", "invented")
