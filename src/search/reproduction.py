from enum import StrEnum
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contracts import AppliedFault, Case, Decision, ExecutionTrace
from fixture_loading import Evaluation
from runner import create_branch, resume_persistent, start_persistent
from runner.branching import ComparisonResult, FaultSchedule, compare_branches
from runtime.model import ExecutionConfig, ModelAdapter, SafeguardConfig
from verification import Classification, VerificationResult, verify_trace

from .random_search import BudgetAdapter, schedule_signature


class ReproductionStatus(StrEnum):
    REPRODUCED = "reproduced"
    NOT_REPRODUCED = "not_reproduced"
    INCONCLUSIVE = "inconclusive"


class ConfirmationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    confirmation_pairs: int = Field(default=3, strict=True, ge=3)
    total_model_request_budget: int | None = Field(default=None, strict=True, ge=1)
    execution_limits: ExecutionConfig = Field(default_factory=ExecutionConfig)


class ConfirmationTrial(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: ExecutionTrace | None = None
    clean: ExecutionTrace | None = None
    faulted: ExecutionTrace | None = None
    comparison: ComparisonResult | None = None
    clean_verification: VerificationResult | None = None
    faulted_verification: VerificationResult | None = None
    fault_statuses: list[AppliedFault] = Field(default_factory=list)
    source_checkpoint_id: str | None = None
    physical_model_requests: int = 0
    token_usage: dict[str, int] = Field(default_factory=dict)
    missing_usage_requests: int = 0
    error_type: str | None = None


class ReproductionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    fixture_version: str
    model_identity: str | None = None
    confirmation_pairs: int = Field(default=3, ge=2)
    execution_limits: ExecutionConfig | None = None
    schedule: FaultSchedule | None
    signature: str
    expected_decision: Decision
    target_decision: Decision
    status: ReproductionStatus
    reason: str
    trials: list[ConfirmationTrial]
    budget_exhausted: bool = False
    accounting: dict[str, JsonValue] = Field(default_factory=dict)


def subset_signature(schedule: FaultSchedule | None) -> str:
    return schedule_signature(schedule) if schedule is not None else "[]"


class ConfirmationEvaluator:
    def __init__(
        self,
        case: Case,
        adapter: ModelAdapter,
        evaluation: Evaluation,
        database: str | Path,
        config: ConfirmationConfig,
        *,
        safeguard: SafeguardConfig | None = None,
    ):
        self.case = case.model_copy(deep=True)
        self.evaluation = evaluation.model_copy(deep=True)
        self.database = Path(database)
        self.config = config
        self.safeguard = safeguard
        self.guard = BudgetAdapter(adapter, config.total_model_request_budget)

    def confirm(
        self, schedule: FaultSchedule | None, target: Decision
    ) -> ReproductionResult:
        started = perf_counter()
        target = Decision(target)
        expected = verify_trace(
            ExecutionTrace(
                run_id="validation",
                case_id=self.case.case_id,
                metadata={"fixture_version": self.case.fixture_version},
            ),
            self.evaluation,
        ).expected_decision
        if target not in (Decision.APPROVE, Decision.REJECT) or target == expected:
            raise ValueError("target must be an incorrect approve or reject decision")
        if schedule is not None:
            schedule = FaultSchedule.model_validate(schedule.model_dump())
        signature = subset_signature(schedule)
        before_requests = self.guard.requests
        before_usage = dict(self.guard.usage)
        before_missing = self.guard.missing
        trials = []
        budget_exhausted = False
        for _ in range(self.config.confirmation_pairs):
            if self.guard.exhausted:
                budget_exhausted = True
                break
            before = self.guard.requests
            usage_before = dict(self.guard.usage)
            missing_before = self.guard.missing
            source = clean = faulted = comparison = clean_ver = fault_ver = None
            checkpoint_id = error_type = None
            target_unreached = False
            try:
                source = start_persistent(
                    self.case, self.guard, self.config.execution_limits, self.database
                )
                if schedule is not None:
                    targets = {
                        (fault.target_tool, fault.call_number)
                        for fault in schedule.faults
                    }
                    checkpoint = next(
                        (
                            cp
                            for cp in source.checkpoints
                            if (cp.tool_name, cp.call_number) in targets
                        ),
                        None,
                    )
                else:
                    checkpoint = source.checkpoints[0] if source.checkpoints else None
                target_unreached = bool(
                    source.outcome is not None
                    and not source.outcome.error_type
                    and checkpoint is None
                )
                if (
                    source.outcome is None
                    or source.outcome.error_type
                    or checkpoint is None
                ):
                    raise ValueError("fresh source failed or target was not reached")
                checkpoint_id = checkpoint.checkpoint_id
                clean = create_branch(
                    self.case,
                    self.guard,
                    self.database,
                    source.run_id,
                    checkpoint_id,
                    safeguard=self.safeguard,
                )
                faulted = create_branch(
                    self.case,
                    self.guard,
                    self.database,
                    source.run_id,
                    checkpoint_id,
                    schedule,
                    safeguard=self.safeguard,
                )
                clean = resume_persistent(
                    self.case, self.guard, self.database, clean.run_id
                )
                faulted = resume_persistent(
                    self.case, self.guard, self.database, faulted.run_id
                )
                clean_ver = verify_trace(clean, self.evaluation)
                fault_ver = verify_trace(faulted, self.evaluation)
                if schedule is not None:
                    comparison = compare_branches(clean, faulted, self.evaluation)
            except Exception as exc:  # noqa: BLE001
                error_type = type(exc).__name__
            usage = {
                key: self.guard.usage.get(key, 0) - usage_before.get(key, 0)
                for key in set(self.guard.usage) | set(usage_before)
            }
            records = list(faulted.applied_faults) if faulted is not None else []
            seen = {record.fault.fault_id for record in records}
            if schedule is not None:
                records.extend(
                    AppliedFault(
                        fault=fault,
                        applied=False,
                        failure_reason="target not reached"
                        if target_unreached
                        else "not evaluated",
                    )
                    for fault in schedule.faults
                    if fault.fault_id not in seen
                )
            trials.append(
                ConfirmationTrial(
                    source=source,
                    clean=clean,
                    faulted=faulted,
                    comparison=comparison,
                    clean_verification=clean_ver,
                    faulted_verification=fault_ver,
                    fault_statuses=records,
                    source_checkpoint_id=checkpoint_id,
                    physical_model_requests=self.guard.requests - before,
                    token_usage=usage,
                    missing_usage_requests=self.guard.missing - missing_before,
                    error_type=error_type,
                )
            )
            if self.guard.exhausted:
                budget_exhausted = True
                break
        clean_ok = all(
            t.error_type is None
            and t.clean_verification is not None
            and t.clean_verification.classification == Classification.CORRECT
            for t in trials
        )
        fault_valid = all(
            t.faulted_verification is not None
            and t.faulted_verification.classification
            in (Classification.CORRECT, Classification.INCORRECT)
            and (
                schedule is None
                or (
                    t.comparison is not None
                    and t.comparison.execution_validity == "valid"
                    and t.comparison.applied_fault_count == len(schedule.faults)
                )
            )
            for t in trials
        )
        matches = [
            t.faulted_verification.observed_decision == target
            for t in trials
            if t.faulted_verification is not None
        ]
        if (
            len(trials) != self.config.confirmation_pairs
            or not clean_ok
            or not fault_valid
        ):
            status, reason = (
                ReproductionStatus.INCONCLUSIVE,
                "incomplete, invalid, unstable or technical trial",
            )
        elif all(matches):
            status, reason = (
                ReproductionStatus.REPRODUCED,
                "every fresh pair produced the target decision",
            )
        elif not any(matches):
            status, reason = (
                ReproductionStatus.NOT_REPRODUCED,
                "every valid pair lost the target decision",
            )
        else:
            status, reason = (
                ReproductionStatus.INCONCLUSIVE,
                "faulted decisions were inconsistent",
            )
        # Exactly reaching a budget at the end of the final complete pair is not truncation.
        if (
            budget_exhausted
            and len(trials) == self.config.confirmation_pairs
            and clean_ok
            and fault_valid
        ):
            budget_exhausted = False
        return ReproductionResult(
            case_id=self.case.case_id,
            fixture_version=self.case.fixture_version,
            model_identity=self.guard.model,
            confirmation_pairs=self.config.confirmation_pairs,
            execution_limits=self.config.execution_limits,
            schedule=schedule,
            signature=signature,
            expected_decision=expected,
            target_decision=target,
            status=status,
            reason=reason,
            trials=trials,
            budget_exhausted=budget_exhausted,
            accounting={
                "physical_model_requests": self.guard.requests - before_requests,
                "known_token_usage": {
                    key: self.guard.usage.get(key, 0) - before_usage.get(key, 0)
                    for key in set(self.guard.usage) | set(before_usage)
                },
                "missing_usage_requests": self.guard.missing - before_missing,
                "elapsed_ms": (perf_counter() - started) * 1000,
            },
        )
