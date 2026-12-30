from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from contracts import Case, Decision
from experiments.engine import _ArtifactSafeAdapter, _write
from fixture_loading import Evaluation
from replay import export_bundle, save_bundle
from replay.bundle import _check_sensitive
from runner.branching import FaultSchedule, _schedule
from runner.graph import _fingerprint
from runtime.model import ExecutionConfig, ModelAdapter, SafeguardConfig
from search import BudgetAdapter
from search.reproduction import (
    ConfirmationConfig,
    ConfirmationEvaluator,
    ReproductionResult,
)
from verification import Classification, verify_trace


class MitigationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    case: Case
    fixture_fingerprint: str
    evaluation: Evaluation
    schedule: FaultSchedule
    model_identity: str | None
    execution_source: Literal["scripted", "live"]
    execution_limits: ExecutionConfig
    safeguard: SafeguardConfig
    requested_pairs: int = Field(ge=3)
    unguarded: ReproductionResult
    guarded: ReproductionResult
    counts: dict[str, JsonValue]
    paired_classifications: list[str]
    accounting: dict[str, JsonValue]
    termination: Literal["completed", "budget_exhausted", "inconclusive"]

    @model_validator(mode="after")
    def validate_evidence(self):
        _check_sensitive(self.model_dump(mode="json"))
        if self.fixture_fingerprint != _fingerprint(self.case):
            raise ValueError("fixture fingerprint mismatch")
        _schedule(self.schedule)
        if (
            self.evaluation.case_id != self.case.case_id
            or self.evaluation.fixture_version != self.case.fixture_version
        ):
            raise ValueError("evaluation does not match fixture")
        for result in (self.unguarded, self.guarded):
            if (
                result.case_id != self.case.case_id
                or result.fixture_version != self.case.fixture_version
                or result.schedule != self.schedule
                or result.model_identity != self.model_identity
                or result.confirmation_pairs != self.requested_pairs
                or len(result.trials) > self.requested_pairs
            ):
                raise ValueError("trial identity or schedule mismatch")
            for trial in result.trials:
                for trace, recorded in (
                    (trial.clean, trial.clean_verification),
                    (trial.faulted, trial.faulted_verification),
                ):
                    if (
                        trace is not None
                        and recorded is not None
                        and verify_trace(trace, self.evaluation) != recorded
                    ):
                        raise ValueError("stored verification disagrees with trace")
        classifications = _pair_classifications(
            self.unguarded, self.guarded, self.requested_pairs
        )
        if self.paired_classifications != classifications or self.counts != {
            "unguarded": _counts(self.unguarded),
            "guarded": _counts(self.guarded),
            "guard_induced_clean_regressions": classifications.count(
                "guard_induced_clean_regression"
            ),
        }:
            raise ValueError("stored mitigation classifications disagree with trials")
        return self


def _counts(result: ReproductionResult) -> dict[str, int]:
    counts = {
        key: 0
        for key in (
            "pairs",
            "valid_pairs",
            "wrong",
            "correct",
            "review",
            "technical",
            "incomplete",
            "invalid",
            "clean_correct",
            "clean_noncorrect",
        )
    }
    for trial in result.trials:
        counts["pairs"] += 1
        clean = trial.clean_verification
        faulted = trial.faulted_verification
        if clean and clean.classification == Classification.CORRECT:
            counts["clean_correct"] += 1
        elif clean and clean.classification in (
            Classification.INCORRECT,
            Classification.REVIEW,
        ):
            counts["clean_noncorrect"] += 1
        if trial.error_type or not clean or not faulted:
            counts["incomplete"] += 1
        elif Classification.TECHNICAL_ERROR in (
            clean.classification,
            faulted.classification,
        ):
            counts["technical"] += 1
        elif Classification.INCOMPLETE in (
            clean.classification,
            faulted.classification,
        ):
            counts["incomplete"] += 1
        elif any(not item.applied for item in trial.fault_statuses) or len(
            trial.fault_statuses
        ) != len(result.schedule.faults):
            counts["invalid"] += 1
        else:
            counts["valid_pairs"] += 1
            key = {
                Classification.CORRECT: "correct",
                Classification.INCORRECT: "wrong",
                Classification.REVIEW: "review",
            }.get(faulted.classification)
            if key:
                counts[key] += 1
    return counts


def _tool_requests(results):
    total = 0
    for result in results:
        for trial in result.trials:
            if trial.source:
                total += trial.source.metadata.get("tool_calls", 0)
            for branch in (trial.clean, trial.faulted):
                if branch:
                    total += max(
                        0,
                        branch.metadata.get("tool_calls", 0)
                        - branch.metadata.get("prefix", {}).get("tool_calls", 0),
                    )
    return total


def _pair_classifications(unguarded, guarded, pairs):
    classifications = []
    for index in range(pairs):
        if index >= len(unguarded.trials) or index >= len(guarded.trials):
            classifications.append("invalid_or_incomplete")
            continue
        before, after = unguarded.trials[index], guarded.trials[index]
        verifications = (
            before.clean_verification,
            before.faulted_verification,
            after.clean_verification,
            after.faulted_verification,
        )
        if (
            before.error_type
            or after.error_type
            or any(v is None for v in verifications)
        ):
            classifications.append("invalid_or_incomplete")
        elif any(
            v.classification == Classification.TECHNICAL_ERROR for v in verifications
        ):
            classifications.append("technical_failure")
        elif any(v.classification == Classification.INCOMPLETE for v in verifications):
            classifications.append("invalid_or_incomplete")
        elif (
            before.clean_verification.classification == Classification.CORRECT
            and after.clean_verification.classification != Classification.CORRECT
        ):
            classifications.append("guard_induced_clean_regression")
        elif (
            before.clean_verification.classification != Classification.CORRECT
            or after.clean_verification.classification != Classification.CORRECT
            or any(not f.applied for t in (before, after) for f in t.fault_statuses)
            or any(
                len(t.fault_statuses) != len(unguarded.schedule.faults)
                for t in (before, after)
            )
        ):
            classifications.append("invalid_or_incomplete")
        elif before.faulted_verification.classification != Classification.INCORRECT:
            classifications.append("no_wrong_decision_before")
        elif after.faulted_verification.classification == Classification.CORRECT:
            classifications.append("corrected_decision")
        elif after.faulted_verification.classification == Classification.REVIEW:
            classifications.append("review_referral")
        else:
            classifications.append("persistent_wrong_decision")
    return classifications


def evaluate_mitigation(
    case: Case,
    evaluation: Evaluation,
    schedule: FaultSchedule,
    adapter: ModelAdapter,
    database: str | Path,
    *,
    execution_limits: ExecutionConfig | None = None,
    safeguard: SafeguardConfig | None = None,
    pairs: int = 3,
    global_request_budget: int | None = None,
    execution_source: Literal["scripted", "live"] = "scripted",
) -> MitigationResult:
    execution_limits = execution_limits or ExecutionConfig()
    safeguard = safeguard or SafeguardConfig(enabled=True)
    if execution_limits.safeguard.enabled:
        raise ValueError("execution limits must describe the unguarded source")
    if not safeguard.enabled:
        raise ValueError("guarded evaluation requires an enabled safeguard")
    if global_request_budget is not None and (
        type(global_request_budget) is not int or global_request_budget < 1
    ):
        raise ValueError("global request budget must be a positive integer")
    if execution_source == "live" and global_request_budget is None:
        raise ValueError("live execution requires a global request budget")
    _schedule(schedule)
    started = perf_counter()
    guard = BudgetAdapter(_ArtifactSafeAdapter(adapter), global_request_budget)
    cfg = ConfirmationConfig(
        confirmation_pairs=pairs, execution_limits=execution_limits
    )
    expected = evaluation.expected_clean_decision
    target = Decision.REJECT if expected == Decision.APPROVE else Decision.APPROVE
    unguarded = ConfirmationEvaluator(case, guard, evaluation, database, cfg).confirm(
        schedule, target
    )
    guarded = ConfirmationEvaluator(
        case, guard, evaluation, database, cfg, safeguard=safeguard
    ).confirm(schedule, target)
    classifications = _pair_classifications(unguarded, guarded, pairs)
    termination = (
        "budget_exhausted"
        if unguarded.budget_exhausted or guarded.budget_exhausted
        else (
            "completed"
            if len(unguarded.trials) == pairs
            and len(guarded.trials) == pairs
            and not any(
                item in ("technical_failure", "invalid_or_incomplete")
                for item in classifications
            )
            else "inconclusive"
        )
    )
    return MitigationResult(
        case=case,
        fixture_fingerprint=_fingerprint(case),
        evaluation=evaluation,
        schedule=schedule,
        model_identity=getattr(adapter, "model", None),
        execution_source=execution_source,
        execution_limits=execution_limits,
        safeguard=safeguard,
        requested_pairs=pairs,
        unguarded=unguarded,
        guarded=guarded,
        counts={
            "unguarded": _counts(unguarded),
            "guarded": _counts(guarded),
            "guard_induced_clean_regressions": classifications.count(
                "guard_induced_clean_regression"
            ),
        },
        paired_classifications=classifications,
        accounting={
            "physical_model_requests": guard.requests,
            "tool_requests": _tool_requests((unguarded, guarded)),
            "known_token_usage": guard.usage,
            "missing_usage_requests": guard.missing,
            "retry_attempts": guard.retries,
            "elapsed_ms": (perf_counter() - started) * 1000,
        },
        termination=termination,
    )


def save_mitigation(result: MitigationResult, path: str | Path):
    _write(Path(path), MitigationResult.model_validate_json(result.model_dump_json()))


def load_mitigation(path: str | Path) -> MitigationResult:
    return MitigationResult.model_validate_json(Path(path).read_text(encoding="utf-8"))


def export_mitigation_bundles(
    result: MitigationResult, database: str | Path, directory: str | Path
) -> list[str]:
    result = MitigationResult.model_validate_json(result.model_dump_json())
    target = Path(directory)
    target.mkdir(exist_ok=False)
    paths = []
    for label, reproduction in (
        ("unguarded", result.unguarded),
        ("guarded", result.guarded),
    ):
        for index, trial in enumerate(reproduction.trials, 1):
            if not (
                trial.source
                and trial.source_checkpoint_id
                and trial.clean
                and trial.faulted
                and trial.comparison
            ):
                continue
            bundle = export_bundle(
                result.case,
                result.evaluation,
                database,
                trial.source.run_id,
                trial.source_checkpoint_id,
                trial.clean,
                trial.faulted,
                execution_source=result.execution_source,
            )
            path = target / f"{label}-{index:03}.json"
            save_bundle(bundle, path)
            paths.append(path.name)
    return paths
