from copy import deepcopy
from enum import StrEnum
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contracts import Case, ExecutionTrace
from runner import create_branch, resume_persistent
from runner.branching import ComparisonResult, compare_branches
from runner.graph import _build, _fingerprint, _settings, _validate
from runner.serialization import save_trace
from runtime.mock import MockTools
from runtime.model import ExecutionConfig, ModelAdapter, SafeguardConfig
from search.random_search import BudgetAdapter

from .bundle import EvidenceBundle


class ReplayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    execution_limits: ExecutionConfig
    total_model_request_budget: int | None = Field(default=None, ge=1, strict=True)


class ReplayClassification(StrEnum):
    MATCHING = "matching_recorded_decision_behavior"
    DECISION_DIVERGENCE = "divergent_decision_behavior"
    CITATION_OR_TOOL_DIVERGENCE = "divergent_citation_or_tool_behavior"
    INVALID_FAULT = "invalid_fault_application"
    TECHNICAL_FAILURE = "technical_failure"
    INCOMPLETE = "incomplete_replay"


class ReplayComparison(BaseModel):
    model_config = ConfigDict(extra="forbid")
    classification: ReplayClassification
    decisions_match: bool
    citations_match: bool
    verification_matches: bool
    tool_sequences_match: bool
    fault_statuses_match: bool
    recorded_decisions: list[str | None]
    fresh_decisions: list[str | None]
    recorded_citations: list[str | None]
    fresh_citations: list[str | None]
    recorded_tool_sequences: list[list[tuple[str, int]]]
    fresh_tool_sequences: list[list[tuple[str, int]]]
    recorded_fault_statuses: dict[str, tuple[bool, str | None]]
    fresh_fault_statuses: dict[str, tuple[bool, str | None]]
    recorded_verification: dict[str, JsonValue]
    fresh_verification: dict[str, JsonValue]
    recorded_errors: list[str | None]
    fresh_errors: list[str | None]
    recorded_accounting: dict[str, JsonValue]
    fresh_logical_accounting: dict[str, JsonValue]


class ReplayResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_id: str
    selected_schedule: str
    clean_trace: ExecutionTrace
    faulted_trace: ExecutionTrace
    verification: ComparisonResult
    comparison: ReplayComparison
    historical_prefix_model_calls: int
    historical_prefix_token_usage: dict[str, int]
    new_model_requests: int
    new_known_token_usage: dict[str, int]
    new_missing_usage_requests: int


def compare_replay(
    bundle: EvidenceBundle,
    clean: ExecutionTrace,
    faulted: ExecutionTrace,
    comparison: ComparisonResult,
    *,
    selected_schedule: str = "original",
) -> ReplayComparison:
    bundle = EvidenceBundle.model_validate_json(bundle.model_dump_json())
    payload = bundle.payload
    if selected_schedule not in ("original", "reduced"):
        raise ValueError("invalid schedule selection")
    recorded = (payload.clean_trace, payload.faulted_trace)
    fresh = (clean, faulted)
    decisions = lambda traces: [
        t.outcome.decision.value if t.outcome and t.outcome.decision else None
        for t in traces
    ]
    citations = lambda traces: [
        t.outcome.cited_policy if t.outcome else None for t in traces
    ]

    def sequences(traces):
        result = []
        for trace in traces:
            counts = {}
            calls = []
            for message in trace.metadata.get("message_history", []):
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    continue
                request = message.get("tool")
                if isinstance(request, dict) and isinstance(request.get("name"), str):
                    name = request["name"]
                    counts[name] = counts.get(name, 0) + 1
                    calls.append((name, counts[name]))
            result.append(calls)
        return result

    schedule = (
        payload.original_schedule
        if selected_schedule == "original"
        else payload.reduced_schedule
    )
    if schedule is None:
        raise ValueError("bundle has no reduced schedule")
    if comparison != compare_branches(clean, faulted, payload.evaluation):
        raise ValueError("fresh comparison does not match traces")
    if faulted.proposed_faults != schedule.faults:
        raise ValueError("fresh fault schedule does not match selection")
    selected_ids = {fault.fault_id for fault in schedule.faults}
    statuses = lambda trace: {
        record.fault.fault_id: (record.applied, record.failure_reason)
        for record in trace.applied_faults
        if record.fault.fault_id in selected_ids
    }
    decision_match = decisions(recorded) == decisions(fresh)
    citation_match = citations(recorded) == citations(fresh)
    tools_match = sequences(recorded) == sequences(fresh)
    verification_match = (
        payload.comparison.clean_verification.classification
        == comparison.clean_verification.classification
        and payload.comparison.faulted_verification.classification
        == comparison.faulted_verification.classification
    )
    faults_match = statuses(payload.faulted_trace) == statuses(faulted)
    if any(
        t.outcome is not None
        and t.outcome.error_type
        in {"GlobalModelBudgetExceeded", "ModelCallLimit", "ToolCallLimit"}
        for t in fresh
    ):
        classification = ReplayClassification.INCOMPLETE
    elif any(t.outcome is not None and t.outcome.error_type for t in fresh):
        classification = ReplayClassification.TECHNICAL_FAILURE
    elif any(t.outcome is None or t.outcome.decision is None for t in fresh):
        classification = ReplayClassification.INCOMPLETE
    elif comparison.execution_validity == "invalid_schedule":
        classification = ReplayClassification.INVALID_FAULT
    elif not decision_match or not verification_match:
        classification = ReplayClassification.DECISION_DIVERGENCE
    elif not citation_match or not tools_match or not faults_match:
        classification = ReplayClassification.CITATION_OR_TOOL_DIVERGENCE
    else:
        classification = ReplayClassification.MATCHING
    return ReplayComparison(
        classification=classification,
        decisions_match=decision_match,
        citations_match=citation_match,
        verification_matches=verification_match,
        tool_sequences_match=tools_match,
        fault_statuses_match=faults_match,
        recorded_decisions=decisions(recorded),
        fresh_decisions=decisions(fresh),
        recorded_citations=citations(recorded),
        fresh_citations=citations(fresh),
        recorded_tool_sequences=sequences(recorded),
        fresh_tool_sequences=sequences(fresh),
        recorded_fault_statuses=statuses(payload.faulted_trace),
        fresh_fault_statuses=statuses(faulted),
        recorded_verification={
            "clean": payload.comparison.clean_verification.model_dump(mode="json"),
            "faulted": payload.comparison.faulted_verification.model_dump(mode="json"),
        },
        fresh_verification={
            "clean": comparison.clean_verification.model_dump(mode="json"),
            "faulted": comparison.faulted_verification.model_dump(mode="json"),
        },
        recorded_errors=[t.outcome.error_type if t.outcome else None for t in recorded],
        fresh_errors=[t.outcome.error_type if t.outcome else None for t in fresh],
        recorded_accounting=deepcopy(payload.comparison.accounting),
        fresh_logical_accounting=deepcopy(comparison.accounting),
    )


def fresh_replay(
    bundle: EvidenceBundle,
    adapter: ModelAdapter,
    config: ReplayConfig,
    output_directory: str | Path,
    *,
    selected_schedule: str = "original",
    expected_case: Case | None = None,
) -> ReplayResult:
    valid = EvidenceBundle.model_validate_json(bundle.model_dump_json())
    payload = valid.payload
    if (
        expected_case is not None
        and _fingerprint(expected_case) != payload.fixture_fingerprint
    ):
        raise ValueError("expected fixture does not match evidence")
    if selected_schedule not in ("original", "reduced"):
        raise ValueError("invalid schedule selection")
    schedule = (
        payload.original_schedule
        if selected_schedule == "original"
        else payload.reduced_schedule
    )
    if schedule is None:
        raise ValueError("bundle has no reduced schedule")
    state = payload.source_state.model_dump(exclude_unset=True)
    if (
        state["model_identity"] is None
        or getattr(adapter, "model", None) != state["model_identity"]
    ):
        raise ValueError("model identity is missing or incompatible")
    if config.execution_limits != ExecutionConfig.model_validate(state["config"]):
        raise ValueError("replay execution settings do not match source")
    safeguard_data = payload.clean_trace.metadata.get("safeguard_config")
    safeguard = (
        SafeguardConfig.model_validate(safeguard_data)
        if safeguard_data is not None
        else None
    )
    directory = Path(output_directory)
    directory.mkdir(exist_ok=False)
    database = directory / "replay.sqlite"
    guard = BudgetAdapter(adapter, config.total_model_request_budget)
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(guard, MockTools(payload.case), saver)
        restored = graph.invoke(
            deepcopy(state),
            config=_settings(state),
            interrupt_before=["deliver"],
            durability="sync",
        )
        _validate(restored, payload.case, payload.source_run_id)
        if graph.get_state(_settings(state)).next != ("deliver",):
            raise ValueError("restored source is not paused before delivery")
    clean = create_branch(
        payload.case,
        guard,
        database,
        payload.source_run_id,
        payload.source_checkpoint_id,
        safeguard=safeguard,
    )
    faulted = create_branch(
        payload.case,
        guard,
        database,
        payload.source_run_id,
        payload.source_checkpoint_id,
        schedule,
        policy_context=payload.policy_context,
        safeguard=safeguard,
    )
    clean = resume_persistent(payload.case, guard, database, clean.run_id)
    faulted = resume_persistent(payload.case, guard, database, faulted.run_id)
    verification = compare_branches(clean, faulted, payload.evaluation)
    behavior = compare_replay(
        valid, clean, faulted, verification, selected_schedule=selected_schedule
    )
    result = ReplayResult(
        bundle_id=payload.bundle_id,
        selected_schedule=selected_schedule,
        clean_trace=clean,
        faulted_trace=faulted,
        verification=verification,
        comparison=behavior,
        historical_prefix_model_calls=state["model_calls"],
        historical_prefix_token_usage=state["token_usage"],
        new_model_requests=guard.requests,
        new_known_token_usage=guard.usage,
        new_missing_usage_requests=guard.missing,
    )
    save_trace(clean, directory / "clean.json")
    save_trace(faulted, directory / "faulted.json")
    with (directory / "replay.json").open("x", encoding="utf-8", newline="\n") as file:
        file.write(result.model_dump_json(indent=2) + "\n")
    return result
