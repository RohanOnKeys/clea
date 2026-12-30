import itertools
import json
import math
import random
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from contracts import Case, ExecutionTrace, Fault
from faults import apply_fault, load_policy_context
from fixture_loading import Evaluation
from runner import create_branch, load_persistent, resume_persistent
from runner.branching import (
    ComparisonResult,
    DecisionComparison,
    FaultSchedule,
    _schedule,
    compare_branches,
)
from runner.graph import _trace
from runtime.model import ExecutionConfig, ModelAdapter
from verification import verify_trace


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    seed: int = Field(strict=True)
    max_candidate_evaluations: int = Field(default=12, strict=True, ge=1)
    min_faults: int = Field(default=1, strict=True, ge=1, le=3)
    max_faults: int = Field(default=3, strict=True, ge=1, le=3)
    total_model_request_budget: int | None = Field(default=None, strict=True, ge=1)
    max_generation_attempts: int = Field(default=5000, strict=True, ge=1)
    execution_limits: ExecutionConfig = Field(default_factory=ExecutionConfig)

    @model_validator(mode="after")
    def bounds(self):
        if self.min_faults > self.max_faults:
            raise ValueError("minimum faults cannot exceed maximum faults")
        return self


class CandidateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    signature: str
    schedule: FaultSchedule
    source_checkpoint_id: str
    classification: str
    comparison: ComparisonResult | None = None
    error_type: str | None = None
    physical_model_requests: int = 0


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    fixture_version: str
    method: str = "seeded_random"
    seed: int
    config: SearchConfig
    model_identity: str | None
    candidates: list[CandidateResult]
    ranking: list[str]
    best_candidate: CandidateResult | None
    candidate_flip_count: int
    accounting: dict[str, JsonValue]
    termination_reason: str


class GlobalModelBudgetExceeded(Exception):
    request_not_attempted = True


class BudgetAdapter:
    def __init__(
        self,
        adapter: ModelAdapter,
        limit: int | None,
        *,
        initial_requests: int = 0,
        initial_usage: dict[str, int] | None = None,
        missing: int = 0,
    ):
        self.adapter = adapter
        self.model = getattr(adapter, "model", None)
        self.limit = limit
        self.requests = initial_requests
        self.usage = dict(initial_usage or {})
        self.missing = missing
        self.retries = 0

    @property
    def exhausted(self):
        return (self.limit is not None and self.requests >= self.limit) or bool(
            getattr(self.adapter, "exhausted", False)
        )

    def record_retry(self):
        self.retries += 1
        callback = getattr(self.adapter, "record_retry", None)
        if callback is not None:
            callback()

    def request(self, messages, timeout_seconds):
        if self.limit is not None and self.requests >= self.limit:
            raise GlobalModelBudgetExceeded("global model request budget exhausted")
        self.requests += 1
        try:
            response = self.adapter.request(messages, timeout_seconds)
        except Exception as exc:
            if getattr(exc, "request_not_attempted", False):
                self.requests -= 1
                raise
            self._add(getattr(exc, "usage", None))
            raise
        self._add(getattr(response, "usage", None))
        return response

    def _add(self, usage):
        if usage is None:
            self.missing += 1
        else:
            for key, value in usage.items():
                self.usage[key] = self.usage.get(key, 0) + value


def fault_signature(fault: Fault) -> str:
    data = {
        "tool": fault.target_tool,
        "call": fault.call_number,
        "field": fault.field,
        "operation": fault.operation.value,
        "parameters": fault.parameters,
    }
    if fault.operation == "reordered_search" and "permutation" not in fault.parameters:
        data["seed"] = fault.seed
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def schedule_signature(schedule: FaultSchedule) -> str:
    # Conflicting paths are rejected, so accepted operations commute.
    _schedule(schedule)
    return json.dumps(
        sorted(fault_signature(fault) for fault in schedule.faults),
        separators=(",", ":"),
    )


def _fields(value, pointer=""):
    if isinstance(value, dict):
        for key, child in sorted(value.items()):
            path = pointer + "/" + key.replace("~", "~0").replace("/", "~1")
            yield path, child, True
            yield from _fields(child, path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            path = pointer + "/" + str(index)
            yield path, child, False
            yield from _fields(child, path)


def generate_candidates(case: Case, clean: ExecutionTrace) -> list[Fault]:
    if (
        clean.case_id != case.case_id
        or clean.metadata.get("fixture_version") != case.fixture_version
    ):
        raise ValueError("clean trace does not match fixture")
    if clean.proposed_faults or clean.applied_faults or clean.parent_run_id is not None:
        raise ValueError("candidate generation requires an unfaulted source trace")
    path = (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "policy_order"
        / "shared"
        / f"{case.fixture_version}.json"
    )
    context = load_policy_context(case, path)
    limits = {
        policy.get("income_limit")
        for policy in context.policies.values()
        if isinstance(policy, dict) and type(policy.get("income_limit")) is int
    }
    found = {}
    for checkpoint in clean.checkpoints:
        if checkpoint.run_id != clean.run_id:
            raise ValueError("checkpoint does not belong to source run")
        for field, value, object_member in _fields(checkpoint.pending_result):
            proposals = []
            if object_member:
                proposals.append(("missing_field", {}))
            if type(value) is bool:
                replacements = [not value]
            elif type(value) is int:
                replacements = sorted(
                    {
                        0,
                        max(0, value - 1),
                        value + 1,
                        *(
                            max(0, limit + delta)
                            for limit in limits
                            for delta in (-1, 0, 1)
                        ),
                    }
                )
            elif type(value) is float:
                replacements = [value - 1.0, value + 1.0]
            elif type(value) is str:
                replacements = ["synthetic_alternative"]
            else:
                replacements = []
            proposals.extend(
                ("value_corruption", {"replacement": item}) for item in replacements
            )
            if isinstance(value, str) and value in context.versions_oldest_first:
                for previous in context.versions_oldest_first[
                    : context.versions_oldest_first.index(value)
                ]:
                    proposals.append(
                        ("stale_lookup", {"replacement_version": previous})
                    )
            if isinstance(value, list) and len(value) > 1:
                proposals.append(
                    (
                        "reordered_search",
                        {"permutation": list(reversed(range(len(value))))},
                    )
                )
            for operation, parameters in proposals:
                candidate = Fault(
                    fault_id="candidate",
                    target_tool=checkpoint.tool_name,
                    call_number=checkpoint.call_number,
                    field=field,
                    operation=operation,
                    parameters=parameters,
                    seed=0,
                )
                _, applied = apply_fault(checkpoint, candidate, policy_context=context)
                if applied.applied:
                    signature = fault_signature(candidate)
                    found.setdefault(signature, candidate)
    result = []
    for index, signature in enumerate(sorted(found)):
        candidate = found[signature].model_copy(deep=True)
        candidate.fault_id = f"fault-{index + 1}"
        result.append(candidate)
    return result


def sample_schedules(candidates: list[Fault], config: SearchConfig):
    rng = random.Random(config.seed)
    seen = set()
    attempts = 0
    rejections = 0
    available = range(config.min_faults, min(config.max_faults, len(candidates)) + 1)
    if not available:
        return [], 0, 0, "space_exhausted"
    combinations = sum(math.comb(len(candidates), n) for n in available)
    exact = None
    if combinations <= 50000:
        exact = set()
        for n in available:
            for members in itertools.combinations(candidates, n):
                try:
                    exact.add(schedule_signature(FaultSchedule(faults=list(members))))
                except ValueError:
                    pass
    schedules = []
    while (
        attempts < config.max_generation_attempts
        and len(schedules) < config.max_candidate_evaluations
    ):
        if exact is not None and len(seen) >= len(exact):
            return schedules, attempts, rejections, "space_exhausted"
        attempts += 1
        size = rng.choice(available)
        schedule = FaultSchedule(faults=rng.sample(candidates, size))
        try:
            signature = schedule_signature(schedule)
        except ValueError:
            rejections += 1
            continue
        if signature in seen:
            rejections += 1
            continue
        seen.add(signature)
        schedules.append(schedule)
    reason = (
        "candidate_budget"
        if len(schedules) == config.max_candidate_evaluations
        else "generation_attempt_limit"
    )
    return schedules, attempts, rejections, reason


def rank_candidates(candidates: list[CandidateResult]) -> list[str]:
    priorities = {
        DecisionComparison.CANDIDATE_FLIP: 0,
        DecisionComparison.CORRECT_TO_CORRECT: 1,
        DecisionComparison.FAULTED_REVIEW: 2,
        DecisionComparison.INVALID_SCHEDULE: 3,
        DecisionComparison.INCORRECT_CLEAN: 4,
        DecisionComparison.INCOMPLETE: 5,
        DecisionComparison.TECHNICAL_FAILURE: 6,
    }

    def key(candidate):
        comparison = candidate.comparison
        return (
            priorities.get(comparison.decision_comparison, 7) if comparison else 7,
            0
            if comparison and comparison.execution_validity == "valid"
            else -(comparison.applied_fault_count if comparison else 0),
            len(candidate.schedule.faults),
            candidate.signature,
        )

    return [candidate.signature for candidate in sorted(candidates, key=key)]


def evaluate_candidate(
    case: Case,
    source: ExecutionTrace,
    adapter: ModelAdapter,
    evaluation: Evaluation,
    database: str | Path,
    schedule: FaultSchedule,
) -> tuple[str, ComparisonResult]:
    targets = {(fault.target_tool, fault.call_number) for fault in schedule.faults}
    checkpoint = next(
        (cp for cp in source.checkpoints if (cp.tool_name, cp.call_number) in targets),
        None,
    )
    if checkpoint is None:
        raise ValueError("schedule has no observed target")
    clean = create_branch(
        case, adapter, database, source.run_id, checkpoint.checkpoint_id
    )
    faulted = create_branch(
        case, adapter, database, source.run_id, checkpoint.checkpoint_id, schedule
    )
    clean = resume_persistent(case, adapter, database, clean.run_id)
    faulted = resume_persistent(case, adapter, database, faulted.run_id)
    return checkpoint.checkpoint_id, compare_branches(clean, faulted, evaluation)


def random_search(
    case: Case,
    clean: ExecutionTrace,
    adapter: ModelAdapter,
    evaluation: Evaluation,
    config: SearchConfig,
    database: str | Path,
    *,
    on_candidate=None,
) -> SearchResult:
    started = perf_counter()
    verify_trace(clean, evaluation)
    saved = load_persistent(case, database, clean.run_id)
    saved_trace = _trace(saved, paused=saved["termination"] is None)
    if (
        clean.checkpoints != saved_trace.checkpoints
        or clean.outcome != saved_trace.outcome
    ):
        raise ValueError("source trace does not match persisted execution")
    if ExecutionConfig.model_validate(saved["config"]) != config.execution_limits:
        raise ValueError("search execution limits must match the source execution")
    if saved["model_identity"] is not None and saved["model_identity"] != getattr(
        adapter, "model", None
    ):
        raise ValueError("search model must match source model")
    source_calls = saved["model_calls"]
    if (
        config.total_model_request_budget is not None
        and source_calls > config.total_model_request_budget
    ):
        raise ValueError("source requests exceed total model request budget")
    guard = BudgetAdapter(
        adapter,
        config.total_model_request_budget,
        initial_requests=source_calls,
        initial_usage=saved["token_usage"],
        missing=saved["usage_missing_requests"],
    )
    pool = generate_candidates(case, clean)
    schedules, attempts, rejections, reason = sample_schedules(pool, config)
    if guard.exhausted:
        reason = "model_request_budget"
    outcomes = []
    for schedule in schedules:
        if guard.exhausted:
            reason = "model_request_budget"
            break
        signature = schedule_signature(schedule)
        targets = {(f.target_tool, f.call_number) for f in schedule.faults}
        checkpoint = next(
            cp for cp in clean.checkpoints if (cp.tool_name, cp.call_number) in targets
        )
        before = guard.requests
        try:
            _, comparison = evaluate_candidate(
                case, clean, guard, evaluation, database, schedule
            )
            outcome = CandidateResult(
                signature=signature,
                schedule=schedule,
                source_checkpoint_id=checkpoint.checkpoint_id,
                classification=comparison.decision_comparison.value,
                comparison=comparison,
                physical_model_requests=guard.requests - before,
            )
        except Exception as exc:  # noqa: BLE001
            outcome = CandidateResult(
                signature=signature,
                schedule=schedule,
                source_checkpoint_id=checkpoint.checkpoint_id,
                classification="evaluation_error",
                error_type=type(exc).__name__,
                physical_model_requests=guard.requests - before,
            )
        outcomes.append(outcome)
        if on_candidate is not None:
            on_candidate(outcome.model_copy(deep=True))
        if guard.exhausted:
            reason = "model_request_budget"
            break
    ranking = rank_candidates(outcomes)
    return SearchResult(
        case_id=case.case_id,
        fixture_version=case.fixture_version,
        seed=config.seed,
        config=config,
        model_identity=getattr(adapter, "model", None),
        candidates=outcomes,
        ranking=ranking,
        best_candidate=next(
            (item for item in outcomes if item.signature == ranking[0]), None
        )
        if ranking
        else None,
        candidate_flip_count=sum(
            c.comparison is not None
            and c.comparison.decision_comparison == DecisionComparison.CANDIDATE_FLIP
            for c in outcomes
        ),
        accounting={
            "candidate_evaluations": len(outcomes),
            "unique_candidate_signatures": len(outcomes),
            "generation_attempts": attempts,
            "generation_rejections": rejections,
            "candidate_pool_size": len(pool),
            "source_model_requests": source_calls,
            "continuation_model_requests": guard.requests - source_calls,
            "physical_model_requests": guard.requests,
            "source_token_usage": saved["token_usage"],
            "physical_known_token_usage": guard.usage,
            "continuation_known_token_usage": {
                key: guard.usage.get(key, 0) - saved["token_usage"].get(key, 0)
                for key in set(guard.usage) | set(saved["token_usage"])
            },
            "source_missing_usage_requests": saved["usage_missing_requests"],
            "physical_missing_usage_requests": guard.missing,
            "continuation_missing_usage_requests": guard.missing
            - saved["usage_missing_requests"],
            "source_active_latency_ms": saved["active_ms"],
            "search_elapsed_ms": (perf_counter() - started) * 1000,
        },
        termination_reason=reason,
    )


def save_search(result: SearchResult, path: str | Path) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(result.model_dump_json(indent=2) + "\n")
