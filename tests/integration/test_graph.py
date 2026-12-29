import pytest

from fixture_loading import load_cases, load_evaluations
from runner import run_agent, run_case
from runtime.mock import MockTools
from runtime.model import (
    ExecutionConfig,
    ModelResponse,
    ModelTimeout,
    TransientModelError,
)
from verification import Classification, verify_trace


class Scripted:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.messages = []

    def request(self, messages, timeout_seconds):
        self.messages.append(messages)
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return ModelResponse.model_validate(value)


def tool(name, **arguments):
    return {"tool": {"name": name, "arguments": arguments}}


def final(decision="approve"):
    return {
        "final": {"decision": decision, "cited_policy": "v2", "evidence": ["income"]},
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


@pytest.fixture
def case():
    return load_cases("development")[0]


def script(decision="approve"):
    return Scripted(
        tool("read_application"),
        tool("get_policy_index"),
        tool("get_policy_version", version="v2"),
        final(decision),
    )


def test_success_and_verification(case):
    adapter = script()
    trace = run_agent(case, adapter, ExecutionConfig())
    assert trace.outcome.decision == "approve"
    assert trace.outcome.model_calls == 4
    assert trace.metadata["token_usage"] == {"input_tokens": 10, "output_tokens": 2}
    assert [c.tool_name for c in trace.checkpoints] == [
        "read_application",
        "get_policy_index",
        "get_policy_version",
    ]
    assert trace.checkpoints[2].pending_result["income_limit"] == 250000
    assert adapter.messages[2][-1]["result"]["search_results"] == ["v2", "v1"]
    assert all(c.message_history[-1]["role"] == "assistant" for c in trace.checkpoints)
    assert "synthetic_inputs" not in str(adapter.messages[0])
    assert "expected_clean_decision" not in str(adapter.messages)
    assert (
        verify_trace(trace, load_evaluations("development")[0]).classification
        == Classification.CORRECT
    )


@pytest.mark.parametrize("decision", ["reject", "review"])
def test_other_final_decisions(case, decision):
    assert (
        run_agent(case, script(decision), ExecutionConfig()).outcome.decision
        == decision
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"tool": {"name": "unknown", "arguments": {}}},
        {"tool": {"name": "get_policy_version", "arguments": {}}},
        {"final": {"decision": "yes", "cited_policy": None, "evidence": []}},
        {
            "final": {
                "decision": "approve",
                "cited_policy": None,
                "evidence": [],
                "model_calls": 4,
            }
        },
    ],
)
def test_invalid_model_response(case, bad):
    trace = run_agent(case, Scripted(bad), ExecutionConfig())
    assert trace.outcome.error_type == "ValidationError"
    assert trace.outcome.model_calls == 1


def test_retries_and_limits(case):
    adapter = Scripted(ModelTimeout(), TransientModelError(), final("review"))
    trace = run_agent(case, adapter, ExecutionConfig(max_retries=2))
    assert trace.outcome.model_calls == 3
    assert trace.outcome.decision == "review"
    trace = run_agent(
        case,
        Scripted(ModelTimeout(), ModelTimeout()),
        ExecutionConfig(max_retries=3, max_model_calls=2),
    )
    assert trace.outcome.error_type == "ModelCallLimit"
    assert trace.outcome.model_calls == 2
    trace = run_agent(case, script(), ExecutionConfig(max_tool_calls=1))
    assert trace.outcome.error_type == "ToolCallLimit"
    assert len(trace.checkpoints) == 1


def test_timeout_exhaustion(case):
    trace = run_agent(
        case, Scripted(ModelTimeout(), ModelTimeout()), ExecutionConfig(max_retries=1)
    )
    assert trace.outcome.error_type == "ModelTimeout"
    assert trace.outcome.model_calls == 2


def test_rejection_for_above_limit_case():
    case = next(c for c in load_cases("heldout") if c.case_id == "S06")
    record = next(e for e in load_evaluations("heldout") if e.case_id == "S06")
    trace = run_agent(case, script("reject"), ExecutionConfig())
    assert verify_trace(trace, record).classification == Classification.CORRECT


def test_final_decision_requires_tools(case):
    trace = run_agent(case, Scripted(final()), ExecutionConfig())
    assert trace.outcome.error_type == "MissingRequiredToolCalls"


@pytest.mark.parametrize(
    "name", ["read_application", "get_policy_index", "get_policy_version"]
)
def test_failure_each_tool_and_partial_trace(case, name):
    class Broken(MockTools):
        def __getattribute__(self, attr):
            if attr == name:
                raise RuntimeError("failure")
            return super().__getattribute__(attr)

    trace = run_agent(case, script(), ExecutionConfig(), tools=Broken(case))
    assert trace.outcome.error_type == "RuntimeError"
    assert len(trace.checkpoints) == [
        "read_application",
        "get_policy_index",
        "get_policy_version",
    ].index(name)


@pytest.mark.parametrize(
    "name", ["read_application", "get_policy_index", "get_policy_version"]
)
def test_mock_failures_each_tool(case, name):
    class Broken(MockTools):
        def __getattribute__(self, attr):
            if attr == name:
                raise RuntimeError("failure")
            return super().__getattribute__(attr)

    trace = run_case(case, Broken(case))
    assert trace.outcome.error_type == "RuntimeError"
    assert len(trace.checkpoints) == [
        "read_application",
        "get_policy_index",
        "get_policy_version",
    ].index(name)


def test_nested_history_isolation(case):
    first = run_agent(case, script(), ExecutionConfig())
    second = run_agent(case, script(), ExecutionConfig())
    first.checkpoints[1].message_history[1]["tool"]["name"] = "changed"
    assert first.checkpoints[2].message_history[1]["tool"]["name"] == "read_application"
    assert (
        second.checkpoints[1].message_history[1]["tool"]["name"] == "read_application"
    )
    mock = run_case(case)
    mock.checkpoints[1].message_history[2]["result"]["annual_income"] = 0
    assert mock.checkpoints[2].message_history[2]["result"]["annual_income"] == 240000
