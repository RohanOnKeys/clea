from enum import StrEnum
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contracts import Decision, Fault
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig
from verification import Classification

from .genetic import GeneticResult
from .random_search import CandidateResult, SearchResult
from .reproduction import (
    ConfirmationConfig,
    ConfirmationEvaluator,
    ReproductionResult,
    ReproductionStatus,
    subset_signature,
)


class ReductionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    max_subset_evaluations: int = Field(default=12, strict=True, ge=1)
    confirmation_pairs: int = Field(default=3, strict=True, ge=3)
    total_model_request_budget: int | None = Field(default=None, strict=True, ge=1)
    execution_limits: ExecutionConfig = Field(default_factory=ExecutionConfig)


class Reproducer(Protocol):
    def confirm(
        self, schedule: FaultSchedule | None, target: Decision
    ) -> ReproductionResult: ...


class ReductionAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["original", "subset", "complement", "deletion"]
    schedule: FaultSchedule | None
    result: ReproductionResult
    cached: bool


class ReductionClassification(StrEnum):
    REDUCED_1_MINIMAL = "reduced_and_1_minimal"
    ORIGINAL_1_MINIMAL = "original_already_1_minimal"
    PARTIAL = "partially_reduced"
    NOT_REPRODUCED = "original_failure_not_reproduced"
    INCONCLUSIVE = "original_failure_inconclusive"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ReductionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    original_schedule: FaultSchedule
    config: ReductionConfig
    original_confirmation: ReproductionResult
    best_schedule: FaultSchedule | None
    original_fault_count: int
    final_fault_count: int
    removed_faults: list[Fault]
    attempts: list[ReductionAttempt]
    deletion_checks: list[ReductionAttempt]
    classification: ReductionClassification
    reduction_ratio: float
    accounting: dict[str, JsonValue]
    termination_reason: str
    provenance: dict[str, JsonValue] = Field(default_factory=dict)


class _BudgetExhausted(Exception):
    pass


def candidate_from_search(
    result: SearchResult | GeneticResult, index: int
) -> tuple[CandidateResult, dict]:
    if index < 1 or index > len(result.candidates):
        raise ValueError("candidate index out of range")
    item = result.candidates[index - 1]
    candidate = item.candidate if isinstance(result, GeneticResult) else item
    if (
        candidate.comparison is None
        or candidate.classification != "candidate_decision_flip"
        or candidate.comparison.decision_comparison != "candidate_decision_flip"
        or candidate.comparison.execution_validity != "valid"
        or candidate.comparison.clean_verification.classification
        != Classification.CORRECT
        or candidate.comparison.faulted_verification.classification
        != Classification.INCORRECT
        or candidate.comparison.source_checkpoint_id != candidate.source_checkpoint_id
        or candidate.comparison.proposed_fault_count != len(candidate.schedule.faults)
        or candidate.comparison.applied_fault_count != len(candidate.schedule.faults)
        or candidate.comparison.failed_faults
        or candidate.signature != subset_signature(candidate.schedule)
        or candidate.comparison.case_id != result.case_id
        or candidate.comparison.fixture_version != result.fixture_version
    ):
        raise ValueError("candidate must be a valid candidate decision flip")
    provenance = {
        "method": result.method,
        "seed": result.seed,
        "candidate_index": index,
        "signature": candidate.signature,
        "case_id": result.case_id,
        "fixture_version": result.fixture_version,
        "model_identity": result.model_identity,
        "execution_limits": result.config.execution_limits.model_dump(mode="json"),
        "source_checkpoint_id": candidate.source_checkpoint_id,
        "clean_run_id": candidate.comparison.clean_run_id,
        "faulted_run_id": candidate.comparison.faulted_run_id,
    }
    if isinstance(result, GeneticResult):
        provenance.update(
            {
                "generation": item.generation,
                "parents": list(item.parents),
                "mutation": item.mutation,
                "fallback": item.fallback,
            }
        )
    return candidate.model_copy(deep=True), provenance


def reduce_faults(
    original: FaultSchedule,
    target: Decision,
    evaluator: Reproducer,
    config: ReductionConfig,
    *,
    provenance: dict | None = None,
) -> ReductionResult:
    started = perf_counter()
    original = FaultSchedule.model_validate(original.model_dump()).model_copy(deep=True)
    subset_signature(original)
    target = Decision(target)
    if target not in (Decision.APPROVE, Decision.REJECT):
        raise ValueError("target must be approve or reject")
    if isinstance(evaluator, ConfirmationEvaluator):
        expected = ConfirmationConfig(
            confirmation_pairs=config.confirmation_pairs,
            total_model_request_budget=config.total_model_request_budget,
            execution_limits=config.execution_limits,
        )
        if evaluator.config != expected:
            raise ValueError("confirmation and reduction settings must match")
    cache: dict[str, ReproductionResult] = {}
    attempts = []
    deletion_checks = []

    def evaluate(schedule: FaultSchedule | None, kind: str) -> ReproductionResult:
        signature = subset_signature(schedule)
        cached = signature in cache
        if not cached:
            if len(cache) >= config.max_subset_evaluations:
                raise _BudgetExhausted
            if (
                isinstance(evaluator, ConfirmationEvaluator)
                and evaluator.guard.limit is not None
                and evaluator.guard.requests >= evaluator.guard.limit
            ):
                raise _BudgetExhausted
            result = evaluator.confirm(
                schedule.model_copy(deep=True) if schedule else None, target
            )
            if result.signature != signature or result.target_decision != target:
                raise ValueError("reproduction result does not match requested subset")
            if cache:
                prior = next(iter(cache.values()))
                if (
                    result.case_id != prior.case_id
                    or result.fixture_version != prior.fixture_version
                    or result.expected_decision != prior.expected_decision
                    or result.model_identity != prior.model_identity
                    or result.confirmation_pairs != prior.confirmation_pairs
                    or result.execution_limits != prior.execution_limits
                ):
                    raise ValueError("reproduction context changed during reduction")
            cache[signature] = result.model_copy(deep=True)
        result = cache[signature].model_copy(deep=True)
        entry = ReductionAttempt(
            kind=kind,
            schedule=schedule.model_copy(deep=True) if schedule else None,
            result=result,
            cached=cached,
        )
        attempts.append(entry)
        if kind == "deletion":
            deletion_checks.append(entry)
        if result.budget_exhausted:
            raise _BudgetExhausted
        return result

    original_exhausted = False
    try:
        original_result = evaluate(original, "original")
    except _BudgetExhausted:
        original_exhausted = True
        original_result = cache.get(subset_signature(original))
        if original_result is None:
            raise ValueError(
                "confirmation budget exhausted before original evaluation"
            ) from None
    current = (
        original.model_copy(deep=True)
        if original_result.status == ReproductionStatus.REPRODUCED
        else None
    )
    classification = (
        "original_failure_not_reproduced"
        if original_result.status == ReproductionStatus.NOT_REPRODUCED
        else "original_failure_inconclusive"
    )
    reason = classification
    if original_exhausted:
        classification = "budget_exhausted"
        reason = "model-request budget exhausted during original confirmation"
    elif current is not None:
        try:
            granularity = 2
            while len(current.faults) > 1:
                count = len(current.faults)
                n = min(granularity, count)
                groups = [
                    current.faults[i * count // n : (i + 1) * count // n]
                    for i in range(n)
                ]
                candidates = [("subset", group) for group in groups]
                candidates += [
                    (
                        "complement",
                        [fault for fault in current.faults if fault not in group],
                    )
                    for group in groups
                ]
                reduced = False
                for kind, genes in candidates:
                    if not genes or len(genes) == count:
                        continue
                    candidate = FaultSchedule(
                        faults=[fault.model_copy(deep=True) for fault in genes]
                    )
                    result = evaluate(candidate, kind)
                    if result.status == ReproductionStatus.REPRODUCED:
                        current = candidate
                        granularity = 2
                        reduced = True
                        break
                if reduced:
                    continue
                if n == count:
                    break
                granularity = min(count, n * 2)
            checks = []
            for index in range(len(current.faults)):
                genes = current.faults[:index] + current.faults[index + 1 :]
                subset = FaultSchedule(faults=genes) if genes else None
                checks.append(evaluate(subset, "deletion"))
            if all(
                result.status == ReproductionStatus.NOT_REPRODUCED for result in checks
            ):
                classification = (
                    "reduced_and_1_minimal"
                    if len(current.faults) < len(original.faults)
                    else "original_already_1_minimal"
                )
                reason = "all individual deletions conclusively lost the target"
            else:
                classification = "partially_reduced"
                reason = "at least one deletion did not conclusively lose the target"
        except _BudgetExhausted:
            classification = "budget_exhausted"
            reason = "subset or model-request budget exhausted"
    counts = {fault.fault_id for fault in current.faults} if current else set()
    unique_results = list(cache.values())
    usage = {}
    for item in unique_results:
        for key, value in item.accounting.get("known_token_usage", {}).items():
            usage[key] = usage.get(key, 0) + value
    return ReductionResult(
        original_schedule=original,
        config=config,
        original_confirmation=original_result,
        best_schedule=current,
        original_fault_count=len(original.faults),
        final_fault_count=len(current.faults) if current else len(original.faults),
        removed_faults=[
            fault.model_copy(deep=True)
            for fault in original.faults
            if current and fault.fault_id not in counts
        ],
        attempts=attempts,
        deletion_checks=deletion_checks,
        classification=classification,
        reduction_ratio=(len(original.faults) - len(current.faults))
        / len(original.faults)
        if current
        else 0,
        accounting={
            "subset_evaluations": len(cache),
            "physical_model_requests": sum(
                item.accounting.get("physical_model_requests", 0)
                for item in unique_results
            ),
            "known_token_usage": usage,
            "missing_usage_requests": sum(
                item.accounting.get("missing_usage_requests", 0)
                for item in unique_results
            ),
            "elapsed_ms": (perf_counter() - started) * 1000,
        },
        termination_reason=reason,
        provenance=provenance or {},
    )


def reduce_search_candidate(
    result: SearchResult | GeneticResult,
    index: int,
    target: Decision,
    evaluator: Reproducer,
    config: ReductionConfig,
) -> ReductionResult:
    candidate, provenance = candidate_from_search(result, index)
    if candidate.comparison.faulted_verification.observed_decision != target:
        raise ValueError("target does not match candidate wrong decision")
    if isinstance(evaluator, ConfirmationEvaluator) and (
        evaluator.case.case_id != result.case_id
        or evaluator.case.fixture_version != result.fixture_version
        or evaluator.config.execution_limits != result.config.execution_limits
        or (
            result.model_identity is not None
            and result.model_identity != evaluator.guard.model
        )
    ):
        raise ValueError("search result is incompatible with confirmation context")
    return reduce_faults(
        candidate.schedule, target, evaluator, config, provenance=provenance
    )


def save_reduction(result: ReductionResult, path: str | Path) -> None:
    payload = ReductionResult.model_validate_json(result.model_dump_json())
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(payload.model_dump_json(indent=2) + "\n")
