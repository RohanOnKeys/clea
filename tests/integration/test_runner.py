import json

import pytest
from pydantic import ValidationError

from contracts import Case, Decision, ExecutionTrace
from runner import load_trace, run_case, save_trace
from runtime.mock import MockTools


@pytest.fixture
def case():
    return Case(
        case_id="S01",
        question="Eligible?",
        fixture_version="1",
        synthetic_inputs={
            "application": {
                "annual_income": 240000,
                "other_conditions_satisfied": True,
            },
            "policy_index": {"current_version": "v2"},
            "policies": {
                "v1": {"income_limit": 200000},
                "v2": {"income_limit": 250000},
            },
        },
    )


def test_clean_run_and_checkpoints(case):
    trace = run_case(case)
    assert trace.outcome.decision == Decision.APPROVE
    assert trace.outcome.cited_policy == "v2"
    assert trace.outcome.model_calls == 0
    assert "verifier_label" not in trace.outcome.model_fields_set
    assert not trace.proposed_faults and not trace.applied_faults
    checkpoints = trace.checkpoints
    assert [c.tool_name for c in checkpoints] == [
        "read_application",
        "get_policy_index",
        "get_policy_version",
    ]
    assert [c.call_number for c in checkpoints] == [1, 1, 1]
    assert [c.parent_checkpoint_id for c in checkpoints] == [
        None,
        checkpoints[0].checkpoint_id,
        checkpoints[1].checkpoint_id,
    ]
    assert all(c.run_id == trace.run_id for c in checkpoints)
    assert checkpoints[2].pending_result == {"income_limit": 250000}
    assert all(c.message_history[-1]["role"] == "assistant" for c in checkpoints)
    assert "read_application" not in checkpoints[0].local_snapshot
    assert checkpoints[1].local_snapshot["read_application"]["annual_income"] == 240000
    checkpoints[1].local_snapshot["read_application"]["annual_income"] = 1
    assert checkpoints[0].pending_result["annual_income"] == 240000
    assert checkpoints[2].local_snapshot["read_application"]["annual_income"] == 240000


@pytest.mark.parametrize(
    ("income", "decision"),
    [(250000, Decision.APPROVE), (250001, Decision.REJECT), (None, Decision.REVIEW)],
)
def test_income_decisions(case, income, decision):
    case.synthetic_inputs["application"]["annual_income"] = income
    assert run_case(case).outcome.decision == decision


def test_decision_uses_tool_result(case):
    tools = MockTools(case)
    tools.data["policies"]["v2"]["income_limit"] = 200000
    assert run_case(case, tools).outcome.decision == Decision.REJECT


def test_determinism_and_isolation(case):
    first, second = run_case(case), run_case(case)
    assert first.run_id != second.run_id
    assert first.outcome.decision == second.outcome.decision
    assert first.outcome.evidence == second.outcome.evidence
    assert [c.tool_name for c in first.checkpoints] == [
        c.tool_name for c in second.checkpoints
    ]
    first.checkpoints[0].pending_result["annual_income"] = 0
    assert second.checkpoints[0].pending_result["annual_income"] == 240000
    assert case.synthetic_inputs["application"]["annual_income"] == 240000


def test_serialization(case, tmp_path):
    trace = run_case(case)
    path = tmp_path / "trace.json"
    save_trace(trace, path)
    assert load_trace(path) == trace
    with pytest.raises(FileExistsError):
        save_trace(trace, path)
    assert load_trace(path) == trace
    path.write_text('{"run_id": 4}', encoding="utf-8")
    with pytest.raises(ValidationError):
        load_trace(path)


def test_null_and_missing_round_trip(tmp_path):
    trace = ExecutionTrace(
        run_id="r",
        case_id="c",
        checkpoints=[
            {"checkpoint_id": "1", "run_id": "r", "tool_name": "x", "call_number": 1},
            {
                "checkpoint_id": "2",
                "run_id": "r",
                "tool_name": "x",
                "call_number": 2,
                "pending_result": None,
            },
        ],
    )
    path = tmp_path / "trace.json"
    save_trace(trace, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert "pending_result" not in data["checkpoints"][0]
    assert data["checkpoints"][1]["pending_result"] is None
    loaded = load_trace(path)
    assert "pending_result" not in loaded.checkpoints[0].model_fields_set
    assert "pending_result" in loaded.checkpoints[1].model_fields_set


def test_failure_retains_partial_trace(case):
    class Broken(MockTools):
        def get_policy_index(self):
            raise RuntimeError("tool unavailable")

    trace = run_case(case, Broken(case))
    assert len(trace.checkpoints) == 1
    assert trace.outcome.error_type == "RuntimeError"
    assert trace.metadata["error_message"] == "tool unavailable"
    assert trace.outcome.latency_ms >= 0
