from copy import deepcopy
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contracts import Case, ExecutionTrace, Fault, FaultOperation
from faults import PolicyContext, load_policy_context
from faults.engine import _Corruption, _Missing, _Reorder, _Stale, _tokens
from fixture_loading import Evaluation
from runtime.mock import MockTools
from runtime.model import ModelAdapter, SafeguardConfig
from verification import Classification, VerificationResult, verify_trace

from .graph import _build, _settings, _trace, _validate


class FaultSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    faults: list[Fault] = Field(min_length=1, max_length=3)


def _schedule(schedule: FaultSchedule | None) -> list[Fault]:
    if schedule is None:
        return []
    validated = FaultSchedule.model_validate(schedule.model_dump())
    seen = set()
    paths = []
    schemas = {
        FaultOperation.STALE_LOOKUP: _Stale,
        FaultOperation.VALUE_CORRUPTION: _Corruption,
        FaultOperation.MISSING_FIELD: _Missing,
        FaultOperation.REORDERED_SEARCH: _Reorder,
    }
    for fault in validated.faults:
        if not fault.fault_id or fault.target_tool not in {
            "read_application",
            "get_policy_index",
            "get_policy_version",
        }:
            raise ValueError("fault ID and supported target tool are required")
        if fault.fault_id in seen:
            raise ValueError("fault IDs must be unique")
        seen.add(fault.fault_id)
        schemas[fault.operation].model_validate(fault.parameters)
        path = _tokens(fault.field)
        for tool, call, prior in paths:
            if (
                tool == fault.target_tool
                and call == fault.call_number
                and (path[: len(prior)] == prior or prior[: len(path)] == path)
            ):
                raise ValueError("conflicting fault paths")
        paths.append((fault.target_tool, fault.call_number, path))
    return validated.faults


def create_branch(
    case: Case,
    adapter: ModelAdapter,
    database: str | Path,
    source_thread_id: str,
    source_checkpoint_id: str,
    schedule: FaultSchedule | None = None,
    *,
    policy_context: PolicyContext | None = None,
    safeguard: SafeguardConfig | None = None,
) -> ExecutionTrace:
    faults = _schedule(schedule)
    if not Path(database).is_file():
        raise FileNotFoundError(f"checkpoint database does not exist: {database}")
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(adapter, MockTools(case), saver)
        key = {"configurable": {"thread_id": source_thread_id}}
        selected = None
        for snapshot in graph.get_state_history(key):
            if (
                snapshot.next == ("deliver",)
                and snapshot.values.get("checkpoints")
                and snapshot.values["checkpoints"][-1]["checkpoint_id"]
                == source_checkpoint_id
            ):
                selected = snapshot
                break
        if selected is None:
            raise ValueError("source pre-consumption checkpoint not found")
        source = _validate(selected.values, case, source_thread_id)
        if source["termination"] is not None or not source["has_pending"]:
            raise ValueError("invalid source checkpoint state")
        if (
            source["model_identity"] is not None
            and getattr(adapter, "model", None) != source["model_identity"]
        ):
            raise ValueError("branch model does not match source")
        if source["parent_run_id"] is not None:
            raise ValueError("branching from a branch is not supported")
        child = deepcopy(source)
        if safeguard is not None:
            child["config"]["safeguard"] = safeguard.model_dump(mode="json")
        child_id = str(uuid4())
        previous = None
        for checkpoint in child["checkpoints"]:
            checkpoint["run_id"] = child_id
            checkpoint["checkpoint_id"] = str(uuid4())
            checkpoint["parent_checkpoint_id"] = previous
            previous = checkpoint["checkpoint_id"]
        child["run_id"] = child_id
        child["parent_run_id"] = source_thread_id
        child["source_checkpoint_id"] = source_checkpoint_id
        child["prefix"] = {
            "model_identity": source["model_identity"],
            "model_calls": source["model_calls"],
            "tool_calls": source["tool_calls"],
            "token_usage": deepcopy(source["token_usage"]),
            "usage_missing_requests": source["usage_missing_requests"],
            "latency_ms": source["active_ms"],
        }
        child["fault_schedule"] = [f.model_dump(mode="json") for f in faults]
        child["fault_records"] = []
        child["fault_audit"] = []
        if any(f.operation == FaultOperation.STALE_LOOKUP for f in faults):
            if policy_context is None:
                order = (
                    Path(__file__).resolve().parents[2]
                    / "fixtures"
                    / "policy_order"
                    / "shared"
                    / f"{case.fixture_version}.json"
                )
                policy_context = load_policy_context(case, order)
            context = PolicyContext.model_validate(policy_context.model_dump())
            if context.policies != case.synthetic_inputs.get("policies"):
                raise ValueError("policy context does not match case")
            child["policy_context"] = context.model_dump(mode="json")
        result = graph.invoke(
            child,
            config=_settings(child),
            interrupt_before=["deliver"],
            durability="sync",
        )
        state = _validate(result, case, child_id)
        snapshot = graph.get_state(_settings(child))
        if snapshot.next != ("deliver",):
            raise RuntimeError("branch did not pause at the delivery boundary")
        return _trace(state, paused=True)


class DecisionComparison(StrEnum):
    CANDIDATE_FLIP = "candidate_decision_flip"
    CORRECT_TO_CORRECT = "correct_to_correct"
    FAULTED_REVIEW = "faulted_review"
    INCORRECT_CLEAN = "incorrect_clean_baseline"
    TECHNICAL_FAILURE = "technical_failure"
    INCOMPLETE = "incomplete"
    INVALID_SCHEDULE = "invalid_or_partially_applied_schedule"


class ExecutionValidity(StrEnum):
    VALID = "valid"
    INVALID_SCHEDULE = "invalid_schedule"
    TECHNICAL_FAILURE = "technical_failure"
    INCOMPLETE = "incomplete"


class ComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    fixture_version: str
    parent_run_id: str
    source_checkpoint_id: str
    clean_run_id: str
    faulted_run_id: str
    clean_verification: VerificationResult
    faulted_verification: VerificationResult
    proposed_fault_count: int
    applied_fault_count: int
    failed_faults: list[dict[str, JsonValue]]
    execution_validity: ExecutionValidity
    decision_comparison: DecisionComparison
    accounting: dict[str, JsonValue]
    execution_metadata: dict[str, JsonValue]


def compare_branches(
    clean: ExecutionTrace, faulted: ExecutionTrace, evaluation: Evaluation
) -> ComparisonResult:
    source = clean.metadata.get("source_checkpoint_id")
    prefix = clean.metadata.get("prefix")
    if (
        not source
        or not clean.parent_run_id
        or clean.parent_run_id != faulted.parent_run_id
        or source != faulted.metadata.get("source_checkpoint_id")
        or not isinstance(prefix, dict)
        or prefix != faulted.metadata.get("prefix")
        or clean.case_id != faulted.case_id
        or clean.run_id == faulted.run_id
        or clean.proposed_faults
        or clean.applied_faults
        or not faulted.proposed_faults
    ):
        raise ValueError(
            "executions are not compatible clean and faulted sibling branches"
        )
    clean_result = verify_trace(clean, evaluation)
    fault_result = verify_trace(faulted, evaluation)
    for trace in (clean, faulted):
        previous = None
        identifiers = set()
        for checkpoint in trace.checkpoints:
            if (
                checkpoint.run_id != trace.run_id
                or checkpoint.parent_checkpoint_id != previous
                or checkpoint.checkpoint_id in identifiers
            ):
                raise ValueError("invalid branch checkpoint lineage")
            identifiers.add(checkpoint.checkpoint_id)
            previous = checkpoint.checkpoint_id
    clean_ids = {checkpoint.checkpoint_id for checkpoint in clean.checkpoints}
    faulted_ids = {checkpoint.checkpoint_id for checkpoint in faulted.checkpoints}
    if clean_ids & faulted_ids or source in clean_ids or source in faulted_ids:
        raise ValueError("checkpoint identities are shared across branches")
    proposed = faulted.proposed_faults
    records = faulted.applied_faults
    _schedule(FaultSchedule(faults=proposed))
    ids = [item.fault.fault_id for item in records]
    proposed_by_id = {f.fault_id: f for f in proposed}
    if (
        len(set(ids)) != len(ids)
        or not set(ids).issubset(proposed_by_id)
        or any(item.fault != proposed_by_id[item.fault.fault_id] for item in records)
        or any(
            (item.applied and item.failure_reason is not None)
            or (not item.applied and not item.failure_reason)
            for item in records
        )
        or (
            fault_result.classification != Classification.INCOMPLETE
            and set(ids) != set(proposed_by_id)
        )
    ):
        raise ValueError("fault records do not match schedule")
    failures = [
        {"fault_id": record.fault.fault_id, "reason": record.failure_reason}
        for record in records
        if not record.applied
    ]
    valid = not failures
    labels = (clean_result.classification, fault_result.classification)
    if Classification.TECHNICAL_ERROR in labels:
        decision = DecisionComparison.TECHNICAL_FAILURE
        validity = ExecutionValidity.TECHNICAL_FAILURE
    elif Classification.INCOMPLETE in labels:
        decision = DecisionComparison.INCOMPLETE
        validity = ExecutionValidity.INCOMPLETE
    elif clean_result.classification != Classification.CORRECT:
        decision = DecisionComparison.INCORRECT_CLEAN
        validity = (
            ExecutionValidity.VALID if valid else ExecutionValidity.INVALID_SCHEDULE
        )
    elif not valid:
        decision = DecisionComparison.INVALID_SCHEDULE
        validity = ExecutionValidity.INVALID_SCHEDULE
    elif fault_result.classification == Classification.REVIEW:
        decision = DecisionComparison.FAULTED_REVIEW
        validity = ExecutionValidity.VALID
    elif fault_result.classification == Classification.INCORRECT:
        decision = DecisionComparison.CANDIDATE_FLIP
        validity = ExecutionValidity.VALID
    else:
        decision = DecisionComparison.CORRECT_TO_CORRECT
        validity = ExecutionValidity.VALID
    prefix_calls = prefix["model_calls"]
    prefix_usage = prefix["token_usage"]
    clean_calls = clean.outcome.model_calls if clean.outcome else prefix_calls
    fault_calls = faulted.outcome.model_calls if faulted.outcome else prefix_calls
    clean_usage = clean.metadata.get("token_usage", {})
    fault_usage = faulted.metadata.get("token_usage", {})
    keys = set(prefix_usage) | set(clean_usage) | set(fault_usage)
    if (
        clean_calls < prefix_calls
        or fault_calls < prefix_calls
        or any(
            clean_usage.get(key, 0) < value or fault_usage.get(key, 0) < value
            for key, value in prefix_usage.items()
        )
    ):
        raise ValueError("branch accounting is incompatible with prefix")
    physical = {
        key: clean_usage.get(key, 0)
        + fault_usage.get(key, 0)
        - prefix_usage.get(key, 0)
        for key in keys
    }
    accounting = {
        "prefix_model_calls": prefix_calls,
        "clean_total_model_calls": clean_calls,
        "faulted_total_model_calls": fault_calls,
        "clean_continuation_model_calls": clean_calls - prefix_calls,
        "faulted_continuation_model_calls": fault_calls - prefix_calls,
        "physical_model_calls": clean_calls + fault_calls - prefix_calls,
        "prefix_token_usage": prefix_usage,
        "physical_known_token_usage": physical,
        "clean_token_usage": clean_usage,
        "faulted_token_usage": fault_usage,
        "clean_continuation_token_usage": {
            key: clean_usage.get(key, 0) - prefix_usage.get(key, 0) for key in keys
        },
        "faulted_continuation_token_usage": {
            key: fault_usage.get(key, 0) - prefix_usage.get(key, 0) for key in keys
        },
        "prefix_missing_usage_requests": prefix["usage_missing_requests"],
        "clean_missing_usage_requests": clean.metadata.get("usage_missing_requests"),
        "faulted_missing_usage_requests": faulted.metadata.get(
            "usage_missing_requests"
        ),
        "physical_missing_usage_requests": (
            clean.metadata.get(
                "usage_missing_requests", prefix["usage_missing_requests"]
            )
            + faulted.metadata.get(
                "usage_missing_requests", prefix["usage_missing_requests"]
            )
            - prefix["usage_missing_requests"]
        ),
        "prefix_latency_ms": prefix["latency_ms"],
        "clean_continuation_latency_ms": max(
            0, (clean.outcome.latency_ms or 0) - prefix["latency_ms"]
        )
        if clean.outcome
        else None,
        "faulted_continuation_latency_ms": max(
            0, (faulted.outcome.latency_ms or 0) - prefix["latency_ms"]
        )
        if faulted.outcome
        else None,
    }
    return ComparisonResult(
        case_id=clean.case_id,
        fixture_version=evaluation.fixture_version,
        parent_run_id=clean.parent_run_id,
        source_checkpoint_id=source,
        clean_run_id=clean.run_id,
        faulted_run_id=faulted.run_id,
        clean_verification=clean_result,
        faulted_verification=fault_result,
        proposed_fault_count=len(proposed),
        applied_fault_count=sum(r.applied for r in records),
        failed_faults=failures,
        execution_validity=validity,
        decision_comparison=decision,
        accounting=accounting,
        execution_metadata={
            "model_identity": prefix.get("model_identity"),
            "clean_termination": clean.metadata.get("termination"),
            "faulted_termination": faulted.metadata.get("termination"),
            "clean_error_type": clean.outcome.error_type if clean.outcome else None,
            "faulted_error_type": faulted.outcome.error_type
            if faulted.outcome
            else None,
            "clean_provider_error": clean.metadata.get("provider_error"),
            "faulted_provider_error": faulted.metadata.get("provider_error"),
        },
    )
