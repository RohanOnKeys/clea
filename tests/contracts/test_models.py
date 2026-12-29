import json

import pytest
from pydantic import ValidationError

from contracts import (
    AppliedFault,
    Case,
    Checkpoint,
    Decision,
    ExecutionTrace,
    Fault,
    FaultOperation,
    Outcome,
)

CASE = {"case_id": "c1", "question": "Eligible?", "fixture_version": "1"}
CHECKPOINT = {
    "checkpoint_id": "p1",
    "run_id": "r1",
    "tool_name": "lookup",
    "call_number": 1,
}
FAULT = {
    "fault_id": "f1",
    "target_tool": "lookup",
    "call_number": 1,
    "field": "income",
    "seed": 0,
    "operation": "missing_field",
}
TRACE = {"run_id": "r1", "case_id": "c1"}


def test_case_round_trip():
    case = Case(
        **CASE, synthetic_inputs={"applicant": {"income": 12000, "notes": None}}
    )
    assert Case.model_validate_json(case.model_dump_json()) == case


@pytest.mark.parametrize(
    "key", ["expected_decision", "answer_key", "expectedAnswer", "verifier_label"]
)
def test_answers_are_separate(key):
    assert key not in Case.model_fields
    with pytest.raises(ValidationError, match="extra_forbidden"):
        Case(**CASE, synthetic_inputs={}, **{key: "approve"})
    with pytest.raises(ValidationError, match="agent-visible"):
        Case(**CASE, synthetic_inputs={"records": [{key: "approve"}]})


@pytest.mark.parametrize(
    "operation",
    ["stale_lookup", "value_corruption", "missing_field", "reordered_search"],
)
def test_operations(operation):
    fault = Fault.model_validate(FAULT | {"operation": operation})
    assert fault.operation is FaultOperation(operation)


@pytest.mark.parametrize("decision", ["approve", "reject", "review"])
def test_decisions(decision):
    assert Outcome(decision=decision).decision is Decision(decision)


def test_nested_trace_round_trip():
    trace = ExecutionTrace(
        **TRACE,
        parent_run_id="r0",
        checkpoints=[
            dict(
                **CHECKPOINT,
                message_history=[{"role": "user", "content": "Eligible?"}],
                pending_result={"income": 12000},
            )
        ],
        proposed_faults=[FAULT],
        applied_faults=[{"fault": FAULT, "applied": True, "before_value": 12000}],
        outcome={
            "decision": "review",
            "cited_policy": "P1",
            "evidence": ["income missing"],
            "model_calls": 1,
            "latency_ms": 2.5,
        },
        metadata={"attempt": 1},
    )
    restored = ExecutionTrace.model_validate_json(trace.model_dump_json())
    assert restored == trace
    assert isinstance(restored.checkpoints[0], Checkpoint)
    assert isinstance(restored.applied_faults[0], AppliedFault)
    assert restored.applied_faults[0].fault == restored.proposed_faults[0]
    assert restored.outcome.decision is Decision.REVIEW
    assert restored.outcome.verifier_label is None


def test_incomplete_run():
    trace = ExecutionTrace(**TRACE)
    assert trace.parent_run_id is trace.outcome is None
    outcome = Outcome(error_type="timeout", latency_ms=0)
    assert outcome.model_calls == 0
    assert outcome.decision is outcome.verifier_label is None
    failed = AppliedFault(fault=FAULT, applied=False, failure_reason="field absent")
    assert failed.failure_reason == "field absent"


def test_missing_and_null_survive_nested_json():
    trace = ExecutionTrace(
        **TRACE,
        checkpoints=[
            CHECKPOINT,
            CHECKPOINT | {"checkpoint_id": "p2", "pending_result": None},
        ],
        applied_faults=[AppliedFault(fault=FAULT, applied=True, before_value=None)],
    )
    payload = trace.model_dump_json()
    data = json.loads(payload)
    assert "pending_result" not in data["checkpoints"][0]
    assert data["checkpoints"][1]["pending_result"] is None
    applied = ExecutionTrace.model_validate_json(payload).applied_faults[0]
    assert "before_value" in applied.model_fields_set
    assert "after_value" not in applied.model_fields_set


@pytest.mark.parametrize(
    ("model", "values"),
    [
        (Case, CASE | {"synthetic_inputs": {}}),
        (Checkpoint, CHECKPOINT),
        (Fault, FAULT),
        (AppliedFault, {"fault": FAULT, "applied": False}),
        (Outcome, {}),
        (ExecutionTrace, TRACE),
    ],
)
def test_forbid_extras_and_isolate_defaults(model, values):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model(**values, unexpected=1)
    first, second = model(**values), model(**values)
    for name in model.model_fields:
        value = getattr(first, name)
        if isinstance(value, (dict, list)):
            assert value is not getattr(second, name)


@pytest.mark.parametrize("number", [0, -1, 1.5, True, "1"])
@pytest.mark.parametrize(
    ("model", "values"), [(Checkpoint, CHECKPOINT), (Fault, FAULT)]
)
def test_one_based_calls(model, values, number):
    with pytest.raises(ValidationError, match="call_number"):
        model.model_validate(values | {"call_number": number})


@pytest.mark.parametrize(
    ("model", "values", "field"),
    [
        (Fault, FAULT | {"operation": "unknown"}, "operation"),
        (Outcome, {"decision": "accept"}, "decision"),
        (Outcome, {"model_calls": -1}, "model_calls"),
        (Outcome, {"model_calls": True}, "model_calls"),
        (Outcome, {"latency_ms": -0.1}, "latency_ms"),
        (Outcome, {"latency_ms": float("inf")}, "latency_ms"),
        (Case, CASE, "synthetic_inputs"),
        (Case, CASE | {"synthetic_inputs": {"bad": object()}}, "synthetic_inputs"),
        (
            ExecutionTrace,
            TRACE | {"checkpoints": [CHECKPOINT | {"extra": 1}]},
            "extra_forbidden",
        ),
    ],
)
def test_invalid_inputs(model, values, field):
    with pytest.raises(ValidationError, match=field):
        model.model_validate(values)
