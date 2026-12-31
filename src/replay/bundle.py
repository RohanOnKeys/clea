import hashlib
import json
import os
import re
import subprocess
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    model_serializer,
    model_validator,
)

from contracts import Case, Decision, ExecutionTrace
from faults import PolicyContext, apply_fault, load_policy_context
from fixture_loading import Evaluation, load_cases, load_evaluations
from runner.branching import (
    ComparisonResult,
    FaultSchedule,
    _schedule,
    compare_branches,
)
from runner.graph import _build, _fingerprint, _SavedState, _validate
from search.reduction import ReductionResult
from search.reproduction import ReproductionResult, ReproductionStatus, subset_signature
from verification import Classification, verify_trace


class EvidencePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_id: str
    schema_version: Literal["1"]
    case: Case
    fixture_fingerprint: str
    evaluation: Evaluation
    source_run_id: str
    source_checkpoint_id: str
    source_state: _SavedState
    policy_context: PolicyContext
    clean_trace: ExecutionTrace
    faulted_trace: ExecutionTrace
    original_schedule: FaultSchedule
    reduced_schedule: FaultSchedule | None = None
    comparison: ComparisonResult
    confirmation: ReproductionResult | None = None
    reduction: ReductionResult | None = None
    execution_source: Literal["scripted", "live"]
    created_at: str
    repository_revision: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def consistent(self):
        try:
            UUID(self.bundle_id)
            created = datetime.fromisoformat(self.created_at)
        except ValueError as exc:
            raise ValueError("invalid bundle ID or creation timestamp") from exc
        if created.tzinfo is None:
            raise ValueError("creation timestamp must include a timezone")
        if self.fixture_fingerprint != _fingerprint(self.case):
            raise ValueError("fixture fingerprint mismatch")
        if (
            self.evaluation.case_id != self.case.case_id
            or self.evaluation.fixture_version != self.case.fixture_version
        ):
            raise ValueError("evaluation does not match case identity")
        state = _validate(
            self.source_state.model_dump(exclude_unset=True),
            self.case,
            self.source_run_id,
        )
        if (
            not state["has_pending"]
            or state["termination"] is not None
            or state["parent_run_id"] is not None
        ):
            raise ValueError("source is not a pre-consumption root checkpoint")
        if (
            not state["checkpoints"]
            or state["checkpoints"][-1]["checkpoint_id"] != self.source_checkpoint_id
        ):
            raise ValueError("source checkpoint identity mismatch")
        if self.policy_context.policies != self.case.synthetic_inputs.get("policies"):
            raise ValueError("policy context does not match fixture")
        _schedule(self.original_schedule)
        if self.faulted_trace.proposed_faults != self.original_schedule.faults:
            raise ValueError("recorded fault schedule does not match trace")
        if self.reduced_schedule is not None:
            _schedule(self.reduced_schedule)
            original = {f.fault_id: f for f in self.original_schedule.faults}
            if any(
                f.fault_id not in original or original[f.fault_id] != f
                for f in self.reduced_schedule.faults
            ):
                raise ValueError("reduced schedule must preserve original faults")
            if [
                f
                for f in self.original_schedule.faults
                if f.fault_id in {r.fault_id for r in self.reduced_schedule.faults}
            ] != self.reduced_schedule.faults:
                raise ValueError("reduced schedule must preserve fault order")
        if self.reduction is not None and (
            self.reduction.original_schedule != self.original_schedule
            or self.reduction.best_schedule != self.reduced_schedule
        ):
            raise ValueError("reduction evidence does not match schedules")
        if self.confirmation is not None and (
            self.confirmation.case_id != self.case.case_id
            or self.confirmation.fixture_version != self.case.fixture_version
            or self.confirmation.schedule != self.original_schedule
        ):
            raise ValueError("confirmation evidence does not match bundle")
        if (
            self.clean_trace.parent_run_id != self.source_run_id
            or self.faulted_trace.parent_run_id != self.source_run_id
        ):
            raise ValueError("branch parent does not match source")
        if self.comparison != compare_branches(
            self.clean_trace, self.faulted_trace, self.evaluation
        ):
            raise ValueError("comparison does not match recorded traces")
        if self.comparison.source_checkpoint_id != self.source_checkpoint_id:
            raise ValueError("comparison source checkpoint does not match")
        if self.clean_trace.metadata.get(
            "safeguard_config"
        ) != self.faulted_trace.metadata.get("safeguard_config"):
            raise ValueError("branch safeguard configurations differ")
        if self.clean_trace.metadata.get("safeguard_config") is not None:
            from runtime.model import SafeguardConfig

            SafeguardConfig.model_validate(
                self.clean_trace.metadata["safeguard_config"]
            )
        prefix = state["checkpoints"]
        for trace in (self.clean_trace, self.faulted_trace):
            history = trace.metadata.get("message_history")
            if (
                not isinstance(history, list)
                or history[: len(state["messages"])] != state["messages"]
            ):
                raise ValueError("branch history does not match source")
            if len(trace.checkpoints) < len(prefix):
                raise ValueError("branch checkpoint prefix is incomplete")
            for original, cloned in zip(prefix, trace.checkpoints, strict=False):
                expected = dict(original)
                actual = cloned.model_dump(mode="json")
                for key in ("run_id", "checkpoint_id", "parent_checkpoint_id"):
                    expected.pop(key, None)
                    actual.pop(key, None)
                if expected != actual:
                    raise ValueError("branch checkpoint prefix differs from source")
            if any(
                history[: len(checkpoint.message_history)] != checkpoint.message_history
                for checkpoint in trace.checkpoints
            ):
                raise ValueError("checkpoint history does not match branch")
            expected_prefix = {
                "model_identity": state["model_identity"],
                "model_calls": state["model_calls"],
                "tool_calls": state["tool_calls"],
                "token_usage": state["token_usage"],
                "usage_missing_requests": state["usage_missing_requests"],
                "latency_ms": state["active_ms"],
            }
            if trace.metadata.get("prefix") != expected_prefix:
                raise ValueError("branch prefix accounting differs from source")
            _validate_deliveries(trace, self.policy_context, len(prefix) - 1)
        if self.confirmation is not None:
            _validate_confirmation(
                self.confirmation, self.evaluation, self.policy_context
            )
            if any(
                trial.source is not None and trial.source.run_id == self.source_run_id
                for trial in self.confirmation.trials
            ):
                raise ValueError("confirmation reused the discovery source")
        if self.reduction is not None:
            _validate_reduction(self.reduction)
            for attempt in self.reduction.attempts:
                _validate_confirmation(
                    attempt.result, self.evaluation, self.policy_context
                )
                if any(
                    trial.source is not None
                    and trial.source.run_id == self.source_run_id
                    for trial in attempt.result.trials
                ):
                    raise ValueError("reduction reused the discovery source")
        return self


def _validate_confirmation(
    confirmation: ReproductionResult, evaluation: Evaluation, context: PolicyContext
) -> None:
    if (
        confirmation.case_id != evaluation.case_id
        or confirmation.fixture_version != evaluation.fixture_version
    ):
        raise ValueError("confirmation fixture identity mismatch")
    expected = verify_trace(
        ExecutionTrace(
            run_id="validation",
            case_id=evaluation.case_id,
            metadata={"fixture_version": evaluation.fixture_version},
        ),
        evaluation,
    ).expected_decision
    if (
        confirmation.confirmation_pairs < 3
        or confirmation.expected_decision != expected
        or confirmation.target_decision not in (Decision.APPROVE, Decision.REJECT)
        or confirmation.target_decision == expected
        or confirmation.signature != subset_signature(confirmation.schedule)
    ):
        raise ValueError("confirmation protocol is inconsistent")
    sources = set()
    run_ids = set()
    for trial in confirmation.trials:
        if trial.source is not None:
            if (
                trial.source.run_id in sources
                or trial.source.case_id != evaluation.case_id
                or trial.source.parent_run_id is not None
                or trial.source.proposed_faults
                or trial.source.applied_faults
            ):
                raise ValueError("confirmation source runs are not independent")
            sources.add(trial.source.run_id)
        for trace in (trial.source, trial.clean, trial.faulted):
            if trace is not None:
                if trace.run_id in run_ids:
                    raise ValueError("confirmation run identities are not unique")
                run_ids.add(trace.run_id)
        if (
            trial.clean is not None
            and trial.faulted is not None
            and (
                trial.source is None
                or trial.clean.run_id == trial.faulted.run_id
                or trial.clean.parent_run_id != trial.source.run_id
                or trial.faulted.parent_run_id != trial.source.run_id
                or trial.source_checkpoint_id
                != trial.clean.metadata.get("source_checkpoint_id")
                or trial.source_checkpoint_id
                != trial.faulted.metadata.get("source_checkpoint_id")
            )
        ):
            raise ValueError("confirmation trial lineage mismatch")
        if trial.source is not None and trial.source_checkpoint_id is not None:
            indices = [
                i
                for i, cp in enumerate(trial.source.checkpoints)
                if cp.checkpoint_id == trial.source_checkpoint_id
            ]
            if len(indices) != 1:
                raise ValueError("confirmation source checkpoint not found")
            for trace in (trial.clean, trial.faulted):
                if trace is not None:
                    _validate_deliveries(trace, context, indices[0])
        if (
            trial.faulted is not None
            and trial.faulted.outcome is not None
            and trial.fault_statuses != trial.faulted.applied_faults
        ):
            raise ValueError("confirmation fault statuses mismatch")
        if (
            trial.faulted is not None
            and confirmation.schedule is not None
            and trial.faulted.proposed_faults != confirmation.schedule.faults
        ):
            raise ValueError("confirmation trial fault schedule mismatch")
        if trial.clean_verification is not None and (
            trial.clean is None
            or trial.clean_verification != verify_trace(trial.clean, evaluation)
        ):
            raise ValueError("confirmation clean verification mismatch")
        if trial.faulted_verification is not None and (
            trial.faulted is None
            or trial.faulted_verification != verify_trace(trial.faulted, evaluation)
        ):
            raise ValueError("confirmation faulted verification mismatch")
        if trial.comparison is not None and (
            trial.clean is None
            or trial.faulted is None
            or trial.comparison
            != compare_branches(trial.clean, trial.faulted, evaluation)
        ):
            raise ValueError("confirmation comparison mismatch")
    trials = confirmation.trials
    clean_ok = all(
        t.error_type is None
        and t.clean_verification is not None
        and t.clean_verification.classification == Classification.CORRECT
        for t in trials
    )
    valid = all(
        t.faulted_verification is not None
        and t.faulted_verification.classification
        in (Classification.CORRECT, Classification.INCORRECT)
        and (
            confirmation.schedule is None
            or (
                t.comparison is not None
                and t.comparison.execution_validity == "valid"
                and t.comparison.applied_fault_count
                == len(confirmation.schedule.faults)
            )
        )
        for t in trials
    )
    matches = [
        t.faulted_verification.observed_decision == confirmation.target_decision
        for t in trials
        if t.faulted_verification is not None
    ]
    if len(trials) != confirmation.confirmation_pairs or not clean_ok or not valid:
        status = ReproductionStatus.INCONCLUSIVE
    elif all(matches):
        status = ReproductionStatus.REPRODUCED
    elif not any(matches):
        status = ReproductionStatus.NOT_REPRODUCED
    else:
        status = ReproductionStatus.INCONCLUSIVE
    if confirmation.status != status:
        raise ValueError("confirmation classification does not match trials")
    if confirmation.accounting.get("physical_model_requests") != sum(
        t.physical_model_requests for t in trials
    ):
        raise ValueError("confirmation request accounting mismatch")
    if confirmation.accounting.get("missing_usage_requests") != sum(
        t.missing_usage_requests for t in trials
    ):
        raise ValueError("confirmation missing usage accounting mismatch")


def _validate_reduction(reduction: ReductionResult) -> None:
    if (
        not reduction.attempts
        or reduction.attempts[0].kind != "original"
        or reduction.attempts[0].result != reduction.original_confirmation
    ):
        raise ValueError("reduction original confirmation mismatch")
    for attempt in reduction.attempts:
        if attempt.result.signature != subset_signature(attempt.schedule):
            raise ValueError("reduction subset signature mismatch")
    if any(
        check.kind != "deletion" or check not in reduction.attempts
        for check in reduction.deletion_checks
    ):
        raise ValueError("reduction deletion check is not in attempt history")
    best = reduction.best_schedule
    if reduction.original_fault_count != len(reduction.original_schedule.faults):
        raise ValueError("reduction original count mismatch")
    if best is not None and (
        reduction.final_fault_count != len(best.faults)
        or not any(
            attempt.result.signature == subset_signature(best)
            and attempt.result.status == ReproductionStatus.REPRODUCED
            for attempt in reduction.attempts
        )
    ):
        raise ValueError("reduction best schedule is not confirmed")
    if reduction.classification in (
        "reduced_and_1_minimal",
        "original_already_1_minimal",
    ):
        best = reduction.best_schedule
        if (
            best is None
            or reduction.original_confirmation.status != ReproductionStatus.REPRODUCED
        ):
            raise ValueError("minimality requires a confirmed schedule")
        expected = {
            subset_signature(
                FaultSchedule(faults=best.faults[:i] + best.faults[i + 1 :])
            )
            if len(best.faults) > 1
            else "[]"
            for i in range(len(best.faults))
        }
        if {
            check.result.signature for check in reduction.deletion_checks
        } != expected or any(
            check.result.status != ReproductionStatus.NOT_REPRODUCED
            for check in reduction.deletion_checks
        ):
            raise ValueError("minimality deletion checks are incomplete")


def _validate_deliveries(
    trace: ExecutionTrace, context: PolicyContext, start_index: int
) -> None:
    events = {}
    ordinals = {}
    for message in trace.metadata.get("message_history", []):
        if isinstance(message, dict) and message.get("role") == "tool":
            name = message.get("name")
            if not isinstance(name, str) or "result" not in message:
                raise ValueError("invalid delivered tool message")
            ordinals[name] = ordinals.get(name, 0) + 1
            events[(name, ordinals[name])] = message["result"]
    checkpoints = {
        (checkpoint.tool_name, checkpoint.call_number)
        for checkpoint in trace.checkpoints
    }
    if not set(events).issubset(checkpoints):
        raise ValueError("tool history contains results without checkpoints")
    records = {record.fault.fault_id: record for record in trace.applied_faults}
    audits = {
        entry["checkpoint_id"]: entry for entry in trace.metadata.get("fault_audit", [])
    }
    expected_audits = set()
    for index, checkpoint in enumerate(trace.checkpoints):
        key = (checkpoint.tool_name, checkpoint.call_number)
        if key not in events:
            if trace.outcome is not None:
                raise ValueError("completed trace is missing a delivered tool result")
            continue
        result = checkpoint.pending_result
        targeted = [
            fault
            for fault in trace.proposed_faults
            if index >= start_index and (fault.target_tool, fault.call_number) == key
        ]
        for fault in targeted:
            temporary = checkpoint.model_copy(deep=True)
            temporary.pending_result = result
            result, applied = apply_fault(temporary, fault, policy_context=context)
            if records.get(fault.fault_id) != applied:
                raise ValueError("applied fault record does not match delivered result")
        if json.dumps(result, sort_keys=True, allow_nan=False) != json.dumps(
            events[key], sort_keys=True, allow_nan=False
        ):
            raise ValueError(
                "delivered tool result does not match checkpoint and schedule"
            )
        if targeted:
            expected_audits.add(checkpoint.checkpoint_id)
            entry = audits.get(checkpoint.checkpoint_id)
            if (
                entry is None
                or entry.get("original_result") != checkpoint.pending_result
                or entry.get("delivered_result") != result
            ):
                raise ValueError("fault audit does not match delivered result")
    if set(audits) != expected_audits:
        raise ValueError("fault audit contains invalid checkpoint references")


def _canonical_data(payload: dict) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical(payload: EvidencePayload) -> bytes:
    return _canonical_data(payload.model_dump(mode="json"))


class EvidenceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")
    payload: EvidencePayload
    sha256: str
    _original_payload: dict | None = PrivateAttr(default=None)

    def _serialized_payload(self):
        normalized = self.payload.model_dump(mode="json")
        if self._original_payload is not None:
            original = EvidencePayload.model_validate(self._original_payload)
            if original.model_dump(mode="json") == normalized:
                return deepcopy(self._original_payload)
        return normalized

    @model_validator(mode="wrap")
    @classmethod
    def preserve_original_payload(cls, value, handler):
        if isinstance(value, cls):
            original = value._serialized_payload()
        elif isinstance(value, dict):
            original = value.get("payload")
            if isinstance(original, EvidencePayload):
                original = original.model_dump(mode="json")
        else:
            original = None
        result = handler(value)
        result._original_payload = deepcopy(original)
        return result

    @model_serializer(mode="wrap")
    def serialize_original_payload(self, handler):
        data = handler(self)
        data["payload"] = self._serialized_payload()
        return data

    @model_validator(mode="before")
    @classmethod
    def integrity_before_normalization(cls, value):
        if isinstance(value, cls):
            payload, digest = value._serialized_payload(), value.sha256
        elif isinstance(value, dict):
            payload, digest = value.get("payload"), value.get("sha256")
            if isinstance(payload, EvidencePayload):
                payload = payload.model_dump(mode="json")
        else:
            raise TypeError("invalid evidence bundle")
        if (
            not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not isinstance(payload, dict)
            or hashlib.sha256(_canonical_data(payload)).hexdigest() != digest
        ):
            raise ValueError("evidence integrity check failed")
        return value

    @model_validator(mode="after")
    def validate_sensitive_content(self):
        EvidencePayload.model_validate_json(self.payload.model_dump_json())
        _check_sensitive(self.payload.model_dump(mode="json"))
        return self


def _check_sensitive(value):
    secrets = [
        v
        for k, v in os.environ.items()
        if any(
            x in k.upper() for x in ("API_KEY", "SECRET", "PASSWORD", "ACCESS_TOKEN")
        )
        and len(v) >= 6
    ]

    def inspect(item):
        if isinstance(item, dict):
            for key, nested in item.items():
                normalized = re.sub(r"[^a-z0-9]", "", key.lower())
                if normalized in {
                    "authorization",
                    "proxyauthorization",
                    "apikey",
                    "xapikey",
                    "password",
                    "secret",
                    "clientsecret",
                    "token",
                    "accesstoken",
                    "refreshtoken",
                    "xauthtoken",
                    "cookie",
                    "setcookie",
                }:
                    raise ValueError("evidence contains a sensitive field")
                inspect(nested)
        elif isinstance(item, list):
            for nested in item:
                inspect(nested)
        elif isinstance(item, str) and (
            any(secret in item for secret in secrets)
            or re.search(
                r"(?i)\b(?:sk-[a-z0-9_-]{8,}|bearer\s+\S+|authorization|api[_ -]?key|password|secret|access[_ -]?token|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,})",
                item,
            )
        ):
            raise ValueError("evidence contains sensitive data")

    inspect(value)


def export_bundle(
    case: Case,
    evaluation: Evaluation,
    database: str | Path,
    source_run_id: str,
    source_checkpoint_id: str,
    clean: ExecutionTrace,
    faulted: ExecutionTrace,
    *,
    execution_source: Literal["scripted", "live"],
    reduced_schedule: FaultSchedule | None = None,
    confirmation: ReproductionResult | None = None,
    reduction: ReductionResult | None = None,
) -> EvidenceBundle:
    cases = [
        item
        for split in ("development", "heldout")
        for item in load_cases(split)
        if item.case_id == case.case_id
    ]
    evaluations = [
        item
        for split in ("development", "heldout")
        for item in load_evaluations(split)
        if item.case_id == case.case_id
    ]
    if (
        len(cases) != 1
        or cases[0] != case
        or len(evaluations) != 1
        or evaluations[0] != evaluation
    ):
        raise ValueError("case and evaluation must match the synthetic fixture library")
    if not Path(database).is_file():
        raise FileNotFoundError("source checkpoint database does not exist")
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(None, None, saver)
        found = next(
            (
                s
                for s in graph.get_state_history(
                    {"configurable": {"thread_id": source_run_id}}
                )
                if s.next == ("deliver",)
                and s.values.get("checkpoints")
                and s.values["checkpoints"][-1]["checkpoint_id"] == source_checkpoint_id
            ),
            None,
        )
        if found is None:
            raise ValueError("source pre-consumption checkpoint not found")
        state = _validate(found.values, case, source_run_id)
    order = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "policy_order"
        / "shared"
        / f"{case.fixture_version}.json"
    )
    context = load_policy_context(case, order)
    revision = None
    metadata = {}
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
            revision = None
        status = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        )
        metadata["working_tree_dirty"] = bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    payload = EvidencePayload(
        bundle_id=str(uuid4()),
        schema_version="1",
        case=case.model_copy(deep=True),
        fixture_fingerprint=_fingerprint(case),
        evaluation=evaluation.model_copy(deep=True),
        source_run_id=source_run_id,
        source_checkpoint_id=source_checkpoint_id,
        source_state=state,
        policy_context=context,
        clean_trace=clean.model_copy(deep=True),
        faulted_trace=faulted.model_copy(deep=True),
        original_schedule=FaultSchedule(faults=faulted.proposed_faults),
        reduced_schedule=reduced_schedule,
        comparison=compare_branches(clean, faulted, evaluation),
        confirmation=confirmation,
        reduction=reduction,
        execution_source=execution_source,
        created_at=datetime.now(UTC).isoformat(),
        repository_revision=revision,
        metadata=metadata,
    )
    return EvidenceBundle(
        payload=payload, sha256=hashlib.sha256(_canonical(payload)).hexdigest()
    )


def save_bundle(bundle: EvidenceBundle, path: str | Path) -> None:
    valid = EvidenceBundle.model_validate_json(bundle.model_dump_json())
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(valid.model_dump_json(indent=2) + "\n")


def load_bundle(
    path: str | Path, *, expected_case: Case | None = None
) -> EvidenceBundle:
    bundle = EvidenceBundle.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if (
        expected_case is not None
        and _fingerprint(expected_case) != bundle.payload.fixture_fingerprint
    ):
        raise ValueError("expected fixture does not match evidence")
    return bundle
