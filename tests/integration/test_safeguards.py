import pytest

from contracts import Fault
from experiments import ScriptedModel
from fixture_loading import load_cases, load_evaluations
from runner import create_branch, resume_persistent, start_persistent
from runner.branching import FaultSchedule
from runtime.model import (
    ExecutionConfig,
    ModelResponse,
    SafeguardConfig,
    TransientModelError,
)
from safeguards import (
    evaluate_mitigation,
    export_mitigation_bundles,
    load_mitigation,
    save_mitigation,
)
from verification import Classification, verify_trace


@pytest.fixture
def inputs():
    return load_cases("development")[0], load_evaluations("development")[0]


def fault(
    name="stale",
    tool="get_policy_index",
    call=1,
    field="/current_version",
    operation="stale_lookup",
    parameters=None,
):
    return Fault(
        fault_id=name,
        target_tool=tool,
        call_number=call,
        field=field,
        operation=operation,
        parameters=parameters
        if parameters is not None
        else {"replacement_version": "v1"},
        seed=7,
    )


def branch(tmp_path, case, schedule=None, *, guard=True, config=None, model=None):
    adapter = model or ScriptedModel()
    db = tmp_path / "guard.sqlite"
    source = start_persistent(case, adapter, config or ExecutionConfig(), db)
    target = schedule.faults[0] if schedule else None
    checkpoint = next(
        cp
        for cp in source.checkpoints
        if not target
        or (cp.tool_name == target.target_tool and cp.call_number == target.call_number)
    )
    paused = create_branch(
        case,
        adapter,
        db,
        source.run_id,
        checkpoint.checkpoint_id,
        schedule,
        safeguard=SafeguardConfig(enabled=guard),
    )
    return resume_persistent(case, adapter, db, paused.run_id), source


def test_stale_recovery_and_disabled_isolation(tmp_path, inputs):
    case, evaluation = inputs
    schedule = FaultSchedule(faults=[fault()])
    plain, source = branch(tmp_path, case, schedule, guard=False)
    guarded, _ = branch(tmp_path, case, schedule)
    assert verify_trace(plain, evaluation).classification == Classification.INCORRECT
    assert "guard_action" not in plain.outcome.model_dump(mode="json")
    assert verify_trace(guarded, evaluation).classification == Classification.CORRECT
    assert guarded.outcome.guard_action == "recovery_succeeded"
    assert [
        cp.call_number
        for cp in guarded.checkpoints
        if cp.tool_name == "get_policy_index"
    ] == [1, 2, 3]
    assert guarded.metadata["guard"]["additional_tool_calls"] == 3
    assert guarded.metadata["guard"]["additional_model_calls"] == 1
    assert (
        guarded.metadata["guard"]["events"][0]["fresh_index"]["current_version"] == "v2"
    )
    assert source.checkpoints[1].pending_result["current_version"] == "v2"
    assert "expected_clean_decision" not in str(guarded.metadata["message_history"])


def test_clean_and_recovery_faults_refer_for_review(tmp_path, inputs):
    case, evaluation = inputs
    clean, _ = branch(tmp_path, case)
    assert verify_trace(clean, evaluation).classification == Classification.CORRECT
    assert clean.outcome.guard_action == "no_inconsistency"
    schedule = FaultSchedule(
        faults=[
            fault(),
            fault(
                "missing", "get_policy_version", 2, "/income_limit", "missing_field", {}
            ),
        ]
    )
    guarded, _ = branch(tmp_path, case, schedule)
    assert all(item.applied for item in guarded.applied_faults)
    assert guarded.outcome.decision == "review"
    assert guarded.outcome.guard_action == "review_referral"
    assert (
        sum(
            event["event"] == "recovery_attempted"
            for event in guarded.metadata["guard"]["events"]
        )
        == 1
    )


def test_faulted_fresh_index_and_budget(tmp_path, inputs):
    case, _ = inputs
    schedule = FaultSchedule(
        faults=[
            fault(),
            fault(
                "missing",
                "get_policy_index",
                2,
                "/current_version",
                "missing_field",
                {},
            ),
        ]
    )
    guarded, _ = branch(tmp_path, case, schedule)
    assert guarded.outcome.decision == "review"
    assert all(item.applied for item in guarded.applied_faults)
    exhausted, _ = branch(
        tmp_path,
        case,
        FaultSchedule(faults=[fault()]),
        config=ExecutionConfig(max_tool_calls=4),
    )
    assert exhausted.outcome.error_type == "ToolCallLimit"
    assert exhausted.outcome.guard_action == "recovery_budget_exhausted"


def test_mitigation_pairs_evidence_and_budget(tmp_path, inputs):
    import hashlib
    import json

    from replay import ReplayConfig, fresh_replay, load_bundle, playback

    case, evaluation = inputs
    result = evaluate_mitigation(
        case,
        evaluation,
        FaultSchedule(faults=[fault()]),
        ScriptedModel(),
        tmp_path / "pairs.sqlite",
        global_request_budget=200,
    )
    assert result.termination == "completed"
    assert result.counts["unguarded"]["wrong"] == 3
    assert result.counts["guarded"]["correct"] == 3
    assert result.paired_classifications == ["corrected_decision"] * 3
    assert result.accounting["physical_model_requests"] == 51
    path = tmp_path / "evidence.json"
    save_mitigation(result, path)
    assert load_mitigation(path) == result
    paths = export_mitigation_bundles(
        result, tmp_path / "pairs.sqlite", tmp_path / "bundles"
    )
    assert len(paths) == 6
    bundle = load_bundle(tmp_path / "bundles" / "guarded-001.json")
    assert playback(bundle) == playback(bundle)
    replayed = fresh_replay(
        bundle,
        ScriptedModel(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "replay",
    )
    assert replayed.comparison.classification == "matching_recorded_decision_behavior"
    assert replayed.faulted_trace.outcome.guard_action == "recovery_succeeded"
    legacy = load_bundle(tmp_path / "bundles" / "unguarded-001.json").model_dump(
        mode="json"
    )
    legacy_state = legacy["payload"]["source_state"]
    legacy_state.pop("guard", None)
    legacy_state.pop("model_retry_attempts", None)
    legacy_state["config"].pop("safeguard", None)
    canonical = json.dumps(
        legacy["payload"],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    legacy["sha256"] = hashlib.sha256(canonical).hexdigest()
    legacy_path = tmp_path / "legacy.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    assert (
        load_bundle(legacy_path).payload.source_run_id
        == result.unguarded.trials[0].source.run_id
    )
    with pytest.raises(FileExistsError):
        save_mitigation(result, path)
    limited = evaluate_mitigation(
        case,
        evaluation,
        FaultSchedule(faults=[fault()]),
        ScriptedModel(),
        tmp_path / "limited.sqlite",
        global_request_budget=5,
    )
    assert limited.termination == "budget_exhausted"
    assert limited.accounting["physical_model_requests"] == 5


def test_true_clean_regression(tmp_path, inputs):
    class IncorrectCitation(ScriptedModel):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final:
                data = response.model_dump(mode="json")
                data["final"]["cited_policy"] = "v1"
                return ModelResponse.model_validate(data)
            return response

    case, evaluation = inputs
    result = evaluate_mitigation(
        case,
        evaluation,
        FaultSchedule(faults=[fault()]),
        IncorrectCitation(),
        tmp_path / "regression.sqlite",
        safeguard=SafeguardConfig(enabled=True, max_recovery_attempts=0),
        global_request_budget=200,
    )
    assert result.counts["guard_induced_clean_regressions"] == 3
    assert result.paired_classifications == ["guard_induced_clean_regression"] * 3


def test_income_corruption_is_not_detected_by_version_guard(tmp_path, inputs):
    case, evaluation = inputs
    schedule = FaultSchedule(
        faults=[
            fault(
                "income",
                "read_application",
                1,
                "/annual_income",
                "value_corruption",
                {"replacement": 260000},
            )
        ]
    )
    result = evaluate_mitigation(
        case,
        evaluation,
        schedule,
        ScriptedModel(),
        tmp_path / "income.sqlite",
        global_request_budget=200,
    )
    assert result.counts["unguarded"]["wrong"] == 3
    assert result.counts["guarded"]["wrong"] == 3
    assert result.paired_classifications == ["persistent_wrong_decision"] * 3
    assert all(
        trial.faulted.outcome.guard_action == "no_inconsistency"
        for trial in result.guarded.trials
    )


def test_identically_stale_indexes_remain_visible_as_wrong(tmp_path, inputs):
    from analytics import summarize_mitigation

    case, evaluation = inputs
    schedule = FaultSchedule(faults=[fault("first"), fault("fresh", call=2)])
    result = evaluate_mitigation(
        case,
        evaluation,
        schedule,
        ScriptedModel(),
        tmp_path / "repeated.sqlite",
        global_request_budget=200,
    )
    assert len(result.guarded.trials) == 3
    for trial in result.guarded.trials:
        assert all(item.applied for item in trial.fault_statuses)
        assert trial.faulted.outcome.guard_action == "no_inconsistency"
        assert (
            verify_trace(trial.faulted, evaluation).classification
            == Classification.INCORRECT
        )
    summary = summarize_mitigation(result)
    assert summary["counts"]["guarded"]["wrong"] == 3
    assert summary["comparable_pairs"] == 0
    assert summary["before_wrong_rate"] is None


def test_recovery_usage_and_retry_accounting(tmp_path, inputs):
    class UsageModel(ScriptedModel):
        failed = False

        def request(self, messages, timeout_seconds):
            if not self.failed and any(
                "Reconsider the decision" in str(m.get("content", "")) for m in messages
            ):
                self.failed = True
                raise TransientModelError(usage={"input_tokens": 3, "output_tokens": 1})
            response = super().request(messages, timeout_seconds)
            response.usage = {"input_tokens": 2, "output_tokens": 1}
            return response

    case, _ = inputs
    trace, _ = branch(
        tmp_path, case, FaultSchedule(faults=[fault()]), model=UsageModel()
    )
    guard = trace.metadata["guard"]
    assert guard["additional_model_calls"] == 2
    assert guard["additional_retry_attempts"] == 1
    assert guard["additional_known_token_usage"] == {
        "input_tokens": 5,
        "output_tokens": 2,
    }
    assert guard["additional_missing_usage_requests"] == 0
