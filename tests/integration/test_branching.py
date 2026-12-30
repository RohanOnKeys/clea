from copy import deepcopy

import pytest

from contracts import Fault
from fixture_loading import load_cases, load_evaluations
from runner import create_branch, load_persistent, resume_persistent, start_persistent
from runner.branching import DecisionComparison, FaultSchedule, compare_branches
from runtime.model import ExecutionConfig, ModelResponse


class EvidenceAgent:
    model = "offline"

    def __init__(self):
        self.histories = []

    def request(self, messages, timeout_seconds):
        self.histories.append(deepcopy(messages))
        results = {
            message["name"]: message["result"]
            for message in messages
            if message["role"] == "tool"
        }
        if "read_application" not in results:
            payload = {"tool": {"name": "read_application", "arguments": {}}}
        elif "get_policy_index" not in results:
            payload = {"tool": {"name": "get_policy_index", "arguments": {}}}
        elif not isinstance(results["get_policy_index"], dict) or not results[
            "get_policy_index"
        ].get("current_version"):
            payload = {
                "final": {"decision": "review", "cited_policy": None, "evidence": []}
            }
        elif "get_policy_version" not in results:
            payload = {
                "tool": {
                    "name": "get_policy_version",
                    "arguments": {
                        "version": results["get_policy_index"]["current_version"]
                    },
                }
            }
        else:
            app, index, policy = (
                results["read_application"],
                results["get_policy_index"],
                results["get_policy_version"],
            )
            income, limit = app.get("annual_income"), (policy or {}).get("income_limit")
            conditions = app.get("other_conditions_satisfied")
            decision = (
                "review"
                if type(income) is not int
                or type(limit) is not int
                or type(conditions) is not bool
                else ("approve" if income <= limit and conditions else "reject")
            )
            payload = {
                "final": {
                    "decision": decision,
                    "cited_policy": index["current_version"],
                    "evidence": [app, policy],
                }
            }
        payload["usage"] = {"input_tokens": 10, "output_tokens": 2}
        return ModelResponse.model_validate(payload)


def make_fault(name, tool, field, operation, params=None, call=1):
    return Fault(
        fault_id=name,
        target_tool=tool,
        call_number=call,
        field=field,
        operation=operation,
        parameters=params or {},
        seed=1,
    )


@pytest.fixture
def setup(tmp_path):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "branches.sqlite"
    source = start_persistent(
        case, EvidenceAgent(), ExecutionConfig(), database, pause_before_delivery=True
    )
    return case, evaluation, database, source


def branch(setup, faults=None):
    case, _, database, source = setup
    agent = EvidenceAgent()
    scheduled = FaultSchedule(faults=faults) if faults is not None else None
    paused = create_branch(
        case,
        agent,
        database,
        source.run_id,
        source.checkpoints[-1].checkpoint_id,
        scheduled,
    )
    result = resume_persistent(case, agent, database, paused.run_id)
    return result, agent


def test_clean_and_value_branch_isolation(setup):
    case, evaluation, database, source = setup
    original = load_persistent(case, database, source.run_id)
    clean, clean_agent = branch(setup)
    changed, agent = branch(
        setup,
        [
            make_fault(
                "income",
                "read_application",
                "/annual_income",
                "value_corruption",
                {"replacement": 260000},
            )
        ],
    )
    assert clean.run_id != changed.run_id != source.run_id
    assert clean.parent_run_id == changed.parent_run_id == source.run_id
    assert (
        clean.metadata["source_checkpoint_id"] == source.checkpoints[-1].checkpoint_id
    )
    assert clean.checkpoints[0].checkpoint_id != source.checkpoints[0].checkpoint_id
    assert clean.checkpoints[0].checkpoint_id != changed.checkpoints[0].checkpoint_id
    assert all(c.run_id == changed.run_id for c in changed.checkpoints)
    assert load_persistent(case, database, source.run_id) == original
    assert clean.outcome.decision == "approve" and changed.outcome.decision == "reject"
    assert changed.checkpoints[0].pending_result["annual_income"] == 240000
    assert (
        changed.metadata["fault_audit"][0]["delivered_result"]["annual_income"]
        == 260000
    )
    assert agent.histories[0][-1]["result"]["annual_income"] == 260000
    assert clean_agent.histories[0][-1]["result"]["annual_income"] == 240000
    assert "fault_schedule" not in str(
        agent.histories
    ) and "expected_clean_decision" not in str(agent.histories)
    comparison = compare_branches(clean, changed, evaluation)
    assert comparison.decision_comparison == DecisionComparison.CANDIDATE_FLIP
    assert comparison.accounting["prefix_model_calls"] == 1
    assert comparison.accounting["physical_model_calls"] == 7
    assert comparison.accounting["physical_known_token_usage"] == {
        "input_tokens": 70,
        "output_tokens": 14,
    }
    resumed_parent = resume_persistent(case, EvidenceAgent(), database, source.run_id)
    assert resumed_parent.outcome.decision == "approve"
    assert (
        load_persistent(case, database, changed.run_id)["parent_run_id"]
        == source.run_id
    )


def test_stale_missing_reordered_and_unreached(setup):
    _, evaluation, _, _ = setup
    clean, _ = branch(setup)
    stale, _ = branch(
        setup,
        [
            make_fault(
                "stale",
                "get_policy_index",
                "/current_version",
                "stale_lookup",
                {"replacement_version": "v1"},
            )
        ],
    )
    assert stale.outcome.decision == "reject" and stale.outcome.cited_policy == "v1"
    assert (
        compare_branches(clean, stale, evaluation).decision_comparison
        == DecisionComparison.CANDIDATE_FLIP
    )
    missing, _ = branch(
        setup,
        [make_fault("missing", "get_policy_version", "/income_limit", "missing_field")],
    )
    assert missing.outcome.decision == "review"
    assert (
        compare_branches(clean, missing, evaluation).decision_comparison
        == DecisionComparison.FAULTED_REVIEW
    )
    reorder, agent = branch(
        setup,
        [
            make_fault(
                "reorder",
                "get_policy_index",
                "/search_results",
                "reordered_search",
                {"permutation": [1, 0]},
            )
        ],
    )
    assert any(
        m.get("result", {}).get("search_results") == ["v1", "v2"]
        for h in agent.histories
        for m in h
        if isinstance(m.get("result"), dict)
    )
    assert (
        compare_branches(clean, reorder, evaluation).decision_comparison
        == DecisionComparison.CORRECT_TO_CORRECT
    )
    unreached, _ = branch(
        setup,
        [
            make_fault(
                "later", "read_application", "/annual_income", "missing_field", call=2
            )
        ],
    )
    assert unreached.applied_faults[0].failure_reason == "target not reached"
    assert (
        compare_branches(clean, unreached, evaluation).decision_comparison
        == DecisionComparison.INVALID_SCHEDULE
    )


def test_multiple_faults_same_and_different_calls(setup):
    faults = [
        make_fault(
            "income",
            "read_application",
            "/annual_income",
            "value_corruption",
            {"replacement": 260000},
        ),
        make_fault(
            "condition",
            "read_application",
            "/other_conditions_satisfied",
            "value_corruption",
            {"replacement": False},
        ),
        make_fault(
            "order",
            "get_policy_index",
            "/search_results",
            "reordered_search",
            {"permutation": [1, 0]},
        ),
    ]
    trace, _ = branch(setup, faults)
    assert len(trace.applied_faults) == 3 and all(
        record.applied for record in trace.applied_faults
    )
    assert len(trace.metadata["fault_audit"]) == 2
    assert (
        trace.metadata["fault_audit"][0]["delivered_result"]["annual_income"] == 260000
    )
    assert (
        trace.metadata["fault_audit"][0]["delivered_result"][
            "other_conditions_satisfied"
        ]
        is False
    )


@pytest.mark.parametrize(
    "faults",
    [
        [
            make_fault("a", "read_application", "/annual_income", "missing_field"),
            make_fault("a", "get_policy_index", "/current_version", "missing_field"),
        ],
        [
            make_fault("a", "read_application", "/annual_income", "missing_field"),
            make_fault("b", "read_application", "/annual_income/x", "missing_field"),
        ],
        [make_fault("a", "unknown", "/x", "missing_field")],
    ],
)
def test_invalid_schedules(setup, faults):
    case, _, database, source = setup
    with pytest.raises(ValueError):
        create_branch(
            case,
            EvidenceAgent(),
            database,
            source.run_id,
            source.checkpoints[-1].checkpoint_id,
            FaultSchedule(faults=faults),
        )


def test_failed_noop_and_unrelated_comparison(setup):
    _, evaluation, _, _ = setup
    clean, _ = branch(setup)
    failed, _ = branch(
        setup,
        [
            make_fault(
                "noop",
                "read_application",
                "/annual_income",
                "value_corruption",
                {"replacement": 240000},
            )
        ],
    )
    assert not failed.applied_faults[0].applied
    assert (
        compare_branches(clean, failed, evaluation).decision_comparison
        == DecisionComparison.INVALID_SCHEDULE
    )
    other = failed.model_copy(deep=True)
    other.parent_run_id = "different"
    with pytest.raises(ValueError, match="compatible"):
        compare_branches(clean, other, evaluation)


def test_failed_missing_target_is_recorded(setup):
    _, evaluation, _, _ = setup
    clean, _ = branch(setup)
    failed, agent = branch(
        setup, [make_fault("missing", "read_application", "/unknown", "missing_field")]
    )
    assert not failed.applied_faults[0].applied
    assert "does not exist" in failed.applied_faults[0].failure_reason
    assert agent.histories[0][-1]["result"]["annual_income"] == 240000
    assert (
        compare_branches(clean, failed, evaluation).decision_comparison
        == DecisionComparison.INVALID_SCHEDULE
    )


def test_invalid_source_and_fixture(setup):
    case, _, database, source = setup
    with pytest.raises(ValueError, match="checkpoint not found"):
        create_branch(case, EvidenceAgent(), database, source.run_id, "missing")
    wrong = load_cases("development")[1]
    with pytest.raises(ValueError, match="fixture"):
        create_branch(
            wrong,
            EvidenceAgent(),
            database,
            source.run_id,
            source.checkpoints[-1].checkpoint_id,
        )


def test_incomplete_and_technical_classification(setup):
    from runtime.model import ProviderError

    case, evaluation, database, source = setup
    clean, _ = branch(setup)
    schedule = FaultSchedule(
        faults=[
            make_fault("later", "get_policy_index", "/current_version", "missing_field")
        ]
    )
    pending = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        source.checkpoints[-1].checkpoint_id,
        schedule,
    )
    assert (
        compare_branches(clean, pending, evaluation).decision_comparison
        == DecisionComparison.INCOMPLETE
    )

    class Broken(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            raise ProviderError(
                "BadRequestError", {"http_status": 400, "message": "safe"}
            )

    failed = resume_persistent(case, Broken(), database, pending.run_id)
    assert failed.metadata["provider_error"]["http_status"] == 400
    assert (
        compare_branches(clean, failed, evaluation).decision_comparison
        == DecisionComparison.TECHNICAL_FAILURE
    )


def test_incorrect_clean_classification(setup):
    _, evaluation, _, _ = setup
    clean, _ = branch(setup)
    changed, _ = branch(
        setup,
        [
            make_fault(
                "income",
                "read_application",
                "/annual_income",
                "value_corruption",
                {"replacement": 260000},
            )
        ],
    )
    clean.outcome.decision = "reject"
    assert (
        compare_branches(clean, changed, evaluation).decision_comparison
        == DecisionComparison.INCORRECT_CLEAN
    )


def test_shared_policy_context_accepts_all_cases():
    from pathlib import Path

    from faults import load_policy_context

    cases = load_cases("development") + load_cases("heldout")
    policies = cases[0].synthetic_inputs["policies"]
    for case in cases:
        assert case.synthetic_inputs["policies"] == policies
        assert case.synthetic_inputs["policy_index"]["current_version"] == "v2"
        context = load_policy_context(case, Path("fixtures/policy_order/shared/1.json"))
        assert context.versions_oldest_first == ["v1", "v2"]


def test_fault_applies_once_across_repeated_pauses(setup):
    case, _, database, source = setup
    f = make_fault(
        "income",
        "read_application",
        "/annual_income",
        "value_corruption",
        {"replacement": 260000},
    )
    branch_trace = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        source.checkpoints[-1].checkpoint_id,
        FaultSchedule(faults=[f]),
    )
    paused_again = resume_persistent(
        case, EvidenceAgent(), database, branch_trace.run_id, pause_before_delivery=True
    )
    assert paused_again.metadata["termination"] == "paused"
    assert len(paused_again.applied_faults) == 1
    complete = resume_persistent(case, EvidenceAgent(), database, branch_trace.run_id)
    assert len(complete.applied_faults) == 1 and complete.applied_faults[0].applied
    assert complete.outcome.decision == "reject"


def test_branch_inherits_remaining_budget(tmp_path):
    case = load_cases("development")[0]
    database = tmp_path / "budget.sqlite"
    source = start_persistent(
        case,
        EvidenceAgent(),
        ExecutionConfig(max_model_calls=1),
        database,
        pause_before_delivery=True,
    )
    branch_trace = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        source.checkpoints[-1].checkpoint_id,
    )
    completed = resume_persistent(case, EvidenceAgent(), database, branch_trace.run_id)
    assert completed.outcome.error_type == "ModelCallLimit"
    assert completed.outcome.model_calls == 1


def test_branch_from_historical_preconsumption_state(setup):
    case, _, database, source = setup
    parent_complete = resume_persistent(case, EvidenceAgent(), database, source.run_id)
    assert parent_complete.outcome.decision == "approve"
    child = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        source.checkpoints[-1].checkpoint_id,
    )
    assert (
        resume_persistent(
            case, EvidenceAgent(), database, child.run_id
        ).outcome.decision
        == "approve"
    )


def test_counterfactual_cli_offline(tmp_path, monkeypatch, capsys):
    from runner.counterfactual import main
    from runtime.model import OpenAIModel

    schedule = FaultSchedule(
        faults=[
            make_fault(
                "income",
                "read_application",
                "/annual_income",
                "value_corruption",
                {"replacement": 260000},
            )
        ]
    )
    schedule_path = tmp_path / "faults.json"
    schedule_path.write_text(schedule.model_dump_json(), encoding="utf-8-sig")
    clean, faulted, comparison = [
        tmp_path / name for name in ("clean.json", "faulted.json", "comparison.json")
    ]
    monkeypatch.setattr(OpenAIModel, "from_env", lambda: EvidenceAgent())
    monkeypatch.setattr(
        "sys.argv",
        [
            "counterfactual",
            "--case",
            "S01",
            "--faults",
            str(schedule_path),
            "--database",
            str(tmp_path / "runs.sqlite"),
            "--clean-output",
            str(clean),
            "--faulted-output",
            str(faulted),
            "--comparison-output",
            str(comparison),
        ],
    )
    main()
    assert clean.is_file() and faulted.is_file() and comparison.is_file()
    assert "candidate_decision_flip" in capsys.readouterr().out
