from types import SimpleNamespace

import httpx
import openai
import pytest

from contracts import ExecutionTrace
from fixture_loading import load_cases, load_evaluations
from runner import load_persistent, resume_persistent, start_persistent
from runner.baseline import BaselineResult, Stability, run_baseline, save_baseline
from runtime.mock import MockTools
from runtime.model import (
    ExecutionConfig,
    OpenAIModel,
    TransientModelError,
)
from tests.integration.test_graph import Scripted, final, script, tool
from verification import Classification, verify_trace


@pytest.fixture
def case():
    return load_cases("development")[0]


def test_pause_reconstruction_and_lineage(case, tmp_path):
    class CountingTools(MockTools):
        def __init__(self, case):
            super().__init__(case)
            self.calls = []

        def read_application(self):
            self.calls.append("application")
            return super().read_application()

    tools = CountingTools(case)
    first = Scripted(
        {
            "tool": {"name": "read_application", "arguments": {}},
            "usage": {"input_tokens": 3},
        }
    )
    db = tmp_path / "checkpoint.sqlite"
    paused = start_persistent(
        case, first, ExecutionConfig(), db, pause_before_delivery=True, tools=tools
    )
    assert paused.metadata["termination"] == "paused"
    state = load_persistent(case, db, paused.run_id)
    assert state["has_pending"]
    assert state["pending_result"]["annual_income"] == 240000
    assert state["messages"][-1]["role"] == "assistant"
    assert state["model_calls"] == state["tool_calls"] == 1
    assert state["token_usage"] == {"input_tokens": 3}
    assert "expected_clean_decision" not in str(state)
    # Mutating a loaded copy must not alter the database.
    state["pending_result"]["annual_income"] = 0
    assert (
        load_persistent(case, db, paused.run_id)["pending_result"]["annual_income"]
        == 240000
    )
    continuation = Scripted(
        tool("get_policy_index"), tool("get_policy_version", version="v2"), final()
    )
    completed = resume_persistent(case, continuation, db, paused.run_id, tools=tools)
    assert completed.run_id == paused.run_id
    assert tools.calls == ["application"]
    assert len(first.messages) == 1 and len(continuation.messages) == 3
    assert completed.checkpoints[0].checkpoint_id == paused.checkpoints[0].checkpoint_id
    assert (
        completed.checkpoints[1].parent_checkpoint_id
        == completed.checkpoints[0].checkpoint_id
    )
    assert completed.outcome.model_calls == 4
    assert completed.metadata["token_usage"] == {"input_tokens": 13, "output_tokens": 2}
    assert completed.metadata["usage_missing_requests"] == 2
    assert (
        verify_trace(completed, load_evaluations("development")[0]).classification
        == Classification.CORRECT
    )
    with pytest.raises(ValueError, match="not paused"):
        resume_persistent(case, continuation, db, paused.run_id)


def test_budget_does_not_reset(case, tmp_path):
    db = tmp_path / "budget.sqlite"
    paused = start_persistent(
        case,
        Scripted(tool("read_application")),
        ExecutionConfig(max_model_calls=1),
        db,
        pause_before_delivery=True,
    )
    continuation = Scripted(final("review"))
    trace = resume_persistent(case, continuation, db, paused.run_id)
    assert trace.outcome.error_type == "ModelCallLimit"
    assert trace.outcome.model_calls == 1
    assert not continuation.messages
    assert len(trace.checkpoints) == 1


def test_tool_budget_does_not_reset(case, tmp_path):
    db = tmp_path / "tool_budget.sqlite"
    paused = start_persistent(
        case,
        Scripted(tool("read_application")),
        ExecutionConfig(max_tool_calls=1),
        db,
        pause_before_delivery=True,
    )
    done = resume_persistent(
        case, Scripted(tool("get_policy_index")), db, paused.run_id
    )
    assert done.outcome.error_type == "ToolCallLimit"
    assert len(done.checkpoints) == 1


def test_failure_after_resume_preserves_partial_trace(case, tmp_path):
    db = tmp_path / "partial.sqlite"
    paused = start_persistent(
        case,
        Scripted(tool("read_application")),
        ExecutionConfig(),
        db,
        pause_before_delivery=True,
    )
    done = resume_persistent(
        case, Scripted(RuntimeError("offline failure")), db, paused.run_id
    )
    assert done.outcome.error_type == "RuntimeError"
    assert done.outcome.model_calls == 2
    assert done.checkpoints == paused.checkpoints
    assert done.metadata["message_history"][-1]["result"]["annual_income"] == 240000


def test_pause_again_after_resume(case, tmp_path):
    db = tmp_path / "multiple.sqlite"
    first = start_persistent(
        case,
        Scripted(tool("read_application")),
        ExecutionConfig(),
        db,
        pause_before_delivery=True,
    )
    second = resume_persistent(
        case,
        Scripted(tool("get_policy_index")),
        db,
        first.run_id,
        pause_before_delivery=True,
    )
    assert second.metadata["termination"] == "paused"
    assert len(second.checkpoints) == 2
    assert (
        second.checkpoints[1].parent_checkpoint_id == first.checkpoints[0].checkpoint_id
    )
    done = resume_persistent(case, Scripted(final("review")), db, first.run_id)
    assert done.outcome.decision == "review"
    assert done.outcome.model_calls == 3


def test_invalid_resume_and_isolation(case, tmp_path):
    db = tmp_path / "threads.sqlite"
    other = load_cases("development")[1]
    one = start_persistent(
        case, script(), ExecutionConfig(), db, pause_before_delivery=True
    )
    two = start_persistent(
        other, script(), ExecutionConfig(), db, pause_before_delivery=True
    )
    assert one.run_id != two.run_id
    assert load_persistent(other, db, two.run_id)["case_id"] == other.case_id
    with pytest.raises(ValueError, match="fixture"):
        resume_persistent(other, script(), db, one.run_id)
    altered = case.model_copy(deep=True)
    altered.fixture_version = "changed"
    with pytest.raises(ValueError, match="fixture"):
        load_persistent(altered, db, one.run_id)
    with pytest.raises(ValueError, match="not found"):
        resume_persistent(case, script(), db, "missing")
    with pytest.raises(FileNotFoundError):
        load_persistent(case, tmp_path / "missing.sqlite", one.run_id)


def test_resume_rejects_changed_model(case, tmp_path):
    original = Scripted(tool("read_application"))
    original.model = "first"
    db = tmp_path / "model.sqlite"
    paused = start_persistent(
        case, original, ExecutionConfig(), db, pause_before_delivery=True
    )
    replacement = Scripted(final("review"))
    replacement.model = "second"
    with pytest.raises(ValueError, match="model"):
        resume_persistent(case, replacement, db, paused.run_id)


def test_explicit_null_pending(case, tmp_path):
    class NullTool(MockTools):
        def read_application(self):
            return None

    db = tmp_path / "null.sqlite"
    paused = start_persistent(
        case,
        Scripted(tool("read_application")),
        ExecutionConfig(),
        db,
        pause_before_delivery=True,
        tools=NullTool(case),
    )
    state = load_persistent(case, db, paused.run_id)
    assert state["has_pending"] and state["pending_result"] is None
    assert "pending_result" in paused.checkpoints[0].model_fields_set
    done = resume_persistent(case, Scripted(final("review")), db, paused.run_id)
    assert done.outcome.decision == "review"


def test_usage_from_malformed_provider_response(case, tmp_path):
    adapter = OpenAIModel.__new__(OpenAIModel)
    adapter.model = "fake"
    response = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=4),
        choices=[SimpleNamespace(message=SimpleNamespace(content="{invalid"))],
    )
    adapter.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))
    )
    trace = start_persistent(case, adapter, ExecutionConfig(), tmp_path / "bad.sqlite")
    assert trace.outcome.error_type == "InvalidModelResponse"
    assert trace.outcome.model_calls == 1
    assert trace.metadata["token_usage"] == {"input_tokens": 7, "output_tokens": 4}
    assert trace.metadata["usage_missing_requests"] == 0


def test_retry_usage_and_missing_usage(case, tmp_path):
    adapter = Scripted(
        TransientModelError("retry", usage={"input_tokens": 5}),
        {"final": {"decision": "review", "cited_policy": None, "evidence": []}},
    )
    trace = start_persistent(
        case, adapter, ExecutionConfig(), tmp_path / "retry.sqlite"
    )
    assert trace.outcome.model_calls == 2
    assert trace.metadata["token_usage"] == {"input_tokens": 5}
    assert trace.metadata["usage_missing_requests"] == 1
    assert (
        "token_usage"
        not in start_persistent(
            case,
            Scripted(final("review") | {"usage": None}),
            ExecutionConfig(),
            tmp_path / "missing.sqlite",
        ).metadata
    )


def test_provider_retry_reported_usage(case, tmp_path):
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(
        429,
        request=request,
        json={"usage": {"prompt_tokens": 6, "completion_tokens": 1}},
    )
    error = openai.RateLimitError("rate limited", response=response, body=None)
    successful = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=4, completion_tokens=2),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"final":{"decision":"review","cited_policy":null,"evidence":[]}}'
                )
            )
        ],
    )
    outputs = iter([error, successful])

    def create(**kwargs):
        output = next(outputs)
        if isinstance(output, Exception):
            raise output
        return output

    adapter = OpenAIModel.__new__(OpenAIModel)
    adapter.model = "fake"
    adapter.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    trace = start_persistent(
        case, adapter, ExecutionConfig(), tmp_path / "retry.sqlite"
    )
    assert trace.outcome.model_calls == 2
    assert trace.metadata["token_usage"] == {"input_tokens": 10, "output_tokens": 3}


def test_baseline_repeatability_and_serialization(tmp_path):
    cases = load_cases("development")
    records = load_evaluations("development")
    responses = []
    for decision in ("approve", "reject", "approve", "approve"):
        responses.extend(
            [
                tool("read_application"),
                tool("get_policy_index"),
                tool("get_policy_version", version="v2"),
                final(decision),
            ]
        )
    result = run_baseline(
        cases,
        records,
        Scripted(*responses),
        ExecutionConfig(),
        tmp_path / "baseline.sqlite",
        model_identity="fake",
        repeats=2,
    )
    assert result.cases[0].stability == Stability.INCONSISTENT
    assert result.cases[1].stability == Stability.CONSISTENTLY_CORRECT
    runs = [run for group in result.cases for run in group.runs]
    assert len({run.raw_trace.run_id for run in runs}) == 4
    assert all(run.raw_trace.outcome.verifier_label is None for run in runs)
    assert all(run.verified_trace.outcome.verifier_label is not None for run in runs)
    path = tmp_path / "baseline.json"
    save_baseline(result, path)
    assert (
        BaselineResult.model_validate_json(path.read_text(encoding="utf-8")) == result
    )
    with pytest.raises(FileExistsError):
        save_baseline(result, path)


@pytest.mark.parametrize(
    ("responses", "expected"),
    [
        ([final("review"), final("review")], Stability.REVIEW),
        ([RuntimeError(), RuntimeError()], Stability.TECHNICAL_FAILURE),
        (
            [
                tool("read_application"),
                tool("get_policy_index"),
                tool("get_policy_version", version="v2"),
                final("reject"),
            ]
            * 2,
            Stability.CONSISTENTLY_INCORRECT,
        ),
    ],
)
def test_baseline_stability_classes(case, tmp_path, responses, expected):
    result = run_baseline(
        [case],
        [load_evaluations("development")[0]],
        Scripted(*responses),
        ExecutionConfig(),
        tmp_path / "baseline.sqlite",
        model_identity="fake",
        repeats=2,
    )
    assert result.cases[0].stability == expected


def test_baseline_incomplete(case, tmp_path, monkeypatch):
    def incomplete(case, adapter, config, database):
        return ExecutionTrace(
            run_id="r",
            case_id=case.case_id,
            metadata={"fixture_version": case.fixture_version},
        )

    monkeypatch.setattr("runner.baseline.start_persistent", incomplete)
    result = run_baseline(
        [case],
        [load_evaluations("development")[0]],
        Scripted(),
        ExecutionConfig(),
        tmp_path / "baseline.sqlite",
        model_identity="fake",
    )
    assert result.cases[0].stability == Stability.INCOMPLETE
