import itertools
import math
import random
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from contracts import Case, ExecutionTrace, Fault
from fixture_loading import Evaluation
from runner import load_persistent
from runner.branching import FaultSchedule
from runner.graph import _trace
from runtime.model import ExecutionConfig, ModelAdapter
from verification import Classification, verify_trace

from .random_search import (
    BudgetAdapter,
    CandidateResult,
    SearchConfig,
    evaluate_candidate,
    fault_signature,
    generate_candidates,
    rank_candidates,
    sample_schedules,
    schedule_signature,
)


class GeneticConfig(SearchConfig):
    population_size: int = Field(default=4, strict=True, ge=1)
    generations: int = Field(default=3, strict=True, ge=1)
    selected_parent_count: int = Field(default=2, strict=True, ge=2)
    offspring_generation_attempt_limit: int = Field(default=1000, strict=True, ge=1)

    @model_validator(mode="after")
    def valid_population(self):
        if self.selected_parent_count > self.population_size:
            raise ValueError("selected parent count cannot exceed population size")
        return self


class GeneticCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate: CandidateResult
    generation: int
    parents: list[str] = Field(default_factory=list)
    crossover_genes: list[str] = Field(default_factory=list)
    mutation: str | None = None
    fallback: bool = False
    rank: int = 0


class GenerationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generation: int
    parents: list[str]
    evaluated: list[str]
    rejected_attempts: int
    fallback_samples: int
    best_candidate: str | None


class GeneticResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: str = "seeded_genetic"
    case_id: str
    fixture_version: str
    model_identity: str | None
    seed: int
    config: GeneticConfig
    candidates: list[GeneticCandidate]
    generations: list[GenerationResult]
    ranking: list[str]
    best_candidate: CandidateResult | None
    candidate_flip_count: int
    accounting: dict[str, JsonValue]
    termination_reason: str


def crossover(
    first: FaultSchedule,
    second: FaultSchedule,
    rng: random.Random,
    config: GeneticConfig,
) -> FaultSchedule:
    first_gene = rng.choice(first.faults)
    second_gene = rng.choice(second.faults)
    genes = {
        fault_signature(first_gene): first_gene,
        fault_signature(second_gene): second_gene,
    }
    remaining = [
        f for f in first.faults + second.faults if fault_signature(f) not in genes
    ]
    rng.shuffle(remaining)
    for gene in remaining:
        if len(genes) >= config.max_faults:
            break
        if rng.choice((False, True)):
            genes.setdefault(fault_signature(gene), gene)
    if not config.min_faults <= len(genes) <= config.max_faults:
        raise ValueError("crossover length outside bounds")
    child = FaultSchedule(
        faults=[gene.model_copy(deep=True) for gene in genes.values()]
    )
    schedule_signature(child)
    return child


def mutate(
    schedule: FaultSchedule,
    pool: list[Fault],
    operation: str,
    rng: random.Random,
    config: GeneticConfig,
) -> FaultSchedule:
    genes = [gene.model_copy(deep=True) for gene in schedule.faults]
    if operation == "add":
        if len(genes) >= config.max_faults or not pool:
            raise ValueError("cannot add a fault")
        genes.append(rng.choice(pool).model_copy(deep=True))
    elif operation == "remove":
        if len(genes) <= config.min_faults:
            raise ValueError("cannot remove a fault")
        genes.pop(rng.randrange(len(genes)))
    elif operation == "replace":
        if not genes or not pool:
            raise ValueError("cannot replace a fault")
        genes[rng.randrange(len(genes))] = rng.choice(pool).model_copy(deep=True)
    else:
        raise ValueError("unknown mutation")
    candidate = FaultSchedule(faults=genes)
    signature = schedule_signature(candidate)
    if signature == schedule_signature(schedule):
        raise ValueError("mutation did not change behavior")
    return candidate


def eligible_parents(
    archive: list[GeneticCandidate], count: int
) -> list[GeneticCandidate]:
    eligible = [
        item
        for item in archive
        if item.candidate.comparison is not None
        and item.candidate.comparison.execution_validity == "valid"
        and item.candidate.comparison.clean_verification.classification
        == Classification.CORRECT
        and item.candidate.comparison.faulted_verification.classification
        in (Classification.CORRECT, Classification.INCORRECT, Classification.REVIEW)
    ]
    order = rank_candidates([item.candidate for item in eligible])
    by_signature = {item.candidate.signature: item for item in eligible}
    return [by_signature[signature] for signature in order[:count]]


def _exhausted(pool: list[Fault], seen: set[str], config: GeneticConfig) -> bool:
    sizes = range(config.min_faults, min(config.max_faults, len(pool)) + 1)
    total = sum(math.comb(len(pool), n) for n in sizes)
    if total > 50000:
        return False
    for size in sizes:
        for genes in itertools.combinations(pool, size):
            try:
                if schedule_signature(FaultSchedule(faults=list(genes))) not in seen:
                    return False
            except ValueError:
                continue
    return True


def genetic_search(
    case: Case,
    clean: ExecutionTrace,
    adapter: ModelAdapter,
    evaluation: Evaluation,
    config: GeneticConfig,
    database: str | Path,
    *,
    on_candidate=None,
) -> GeneticResult:
    started = perf_counter()
    verify_trace(clean, evaluation)
    saved = load_persistent(case, database, clean.run_id)
    expected = _trace(saved, paused=saved["termination"] is None)
    if clean.checkpoints != expected.checkpoints or clean.outcome != expected.outcome:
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
    initial_config = SearchConfig(
        seed=config.seed,
        max_candidate_evaluations=min(
            config.population_size, config.max_candidate_evaluations
        ),
        min_faults=config.min_faults,
        max_faults=config.max_faults,
        max_generation_attempts=config.max_generation_attempts,
        execution_limits=config.execution_limits,
    )
    initial, initial_attempts, initial_rejected, initial_reason = sample_schedules(
        pool, initial_config
    )
    rng = random.Random(config.seed)
    archive: list[GeneticCandidate] = []
    summaries = []
    seen: set[str] = set()
    total_rejected = initial_rejected
    total_attempts = initial_attempts
    termination = "generations_complete"

    def evaluate(schedule, generation, parents, crossover_genes, mutation, fallback):
        schedule = schedule.model_copy(deep=True)
        signature = schedule_signature(schedule)
        seen.add(signature)
        targets = {(fault.target_tool, fault.call_number) for fault in schedule.faults}
        checkpoint = next(
            cp for cp in clean.checkpoints if (cp.tool_name, cp.call_number) in targets
        )
        before = guard.requests
        try:
            _, comparison = evaluate_candidate(
                case, clean, guard, evaluation, database, schedule
            )
            result = CandidateResult(
                signature=signature,
                schedule=schedule,
                source_checkpoint_id=checkpoint.checkpoint_id,
                classification=comparison.decision_comparison.value,
                comparison=comparison,
                physical_model_requests=guard.requests - before,
            )
        except Exception as exc:  # noqa: BLE001
            result = CandidateResult(
                signature=signature,
                schedule=schedule,
                source_checkpoint_id=checkpoint.checkpoint_id,
                classification="evaluation_error",
                error_type=type(exc).__name__,
                physical_model_requests=guard.requests - before,
            )
        archive.append(
            GeneticCandidate(
                candidate=result,
                generation=generation,
                parents=parents,
                crossover_genes=crossover_genes,
                mutation=mutation,
                fallback=fallback,
            )
        )
        if on_candidate is not None:
            on_candidate(archive[-1].model_copy(deep=True))

    for generation in range(1, config.generations + 1):
        parent_items = (
            eligible_parents(archive, config.selected_parent_count)
            if generation > 1
            else []
        )
        parent_ids = [item.candidate.signature for item in parent_items]
        evaluated = []
        rejected = initial_rejected if generation == 1 else 0
        fallbacks = 0
        attempts = 0
        while len(evaluated) < config.population_size:
            if len(archive) >= config.max_candidate_evaluations:
                termination = "candidate_budget"
                break
            if guard.exhausted:
                termination = "model_request_budget"
                break
            parents = []
            crossover_genes = []
            mutation = None
            fallback = False
            if generation == 1:
                if len(evaluated) >= len(initial):
                    termination = initial_reason
                    break
                schedule = initial[len(evaluated)]
            else:
                schedule = None
                while attempts < config.offspring_generation_attempt_limit:
                    attempts += 1
                    total_attempts += 1
                    try:
                        if len(
                            parent_items
                        ) < config.selected_parent_count or attempts > max(
                            1, config.offspring_generation_attempt_limit // 2
                        ):
                            fallback = True
                            parents = []
                            crossover_genes = []
                            mutation = None
                            size = rng.randint(
                                config.min_faults, min(config.max_faults, len(pool))
                            )
                            candidate = FaultSchedule(faults=rng.sample(pool, size))
                        else:
                            selected = rng.sample(parent_items, 2)
                            parents = [item.candidate.signature for item in selected]
                            crossed = crossover(
                                selected[0].candidate.schedule,
                                selected[1].candidate.schedule,
                                rng,
                                config,
                            )
                            crossover_genes = [
                                fault_signature(fault) for fault in crossed.faults
                            ]
                            mutation = rng.choice(("none", "add", "remove", "replace"))
                            candidate = (
                                crossed
                                if mutation == "none"
                                else mutate(crossed, pool, mutation, rng, config)
                            )
                        signature = schedule_signature(candidate)
                        if signature in seen:
                            raise ValueError("previously evaluated schedule")
                        schedule = candidate
                        break
                    except ValueError:
                        rejected += 1
                        total_rejected += 1
                if schedule is None:
                    termination = (
                        "space_exhausted"
                        if _exhausted(pool, seen, config)
                        else "generation_attempt_limit"
                    )
                    break
            if fallback:
                fallbacks += 1
            evaluate(schedule, generation, parents, crossover_genes, mutation, fallback)
            evaluated.append(schedule_signature(schedule))
        order = rank_candidates([item.candidate for item in archive])
        summaries.append(
            GenerationResult(
                generation=generation,
                parents=parent_ids,
                evaluated=evaluated,
                rejected_attempts=rejected,
                fallback_samples=fallbacks,
                best_candidate=order[0] if order else None,
            )
        )
        if termination != "generations_complete":
            break
    order = rank_candidates([item.candidate for item in archive])
    ranks = {signature: index + 1 for index, signature in enumerate(order)}
    for item in archive:
        item.rank = ranks[item.candidate.signature]
    best = next(
        (
            item.candidate
            for item in archive
            if order and item.candidate.signature == order[0]
        ),
        None,
    )
    return GeneticResult(
        case_id=case.case_id,
        fixture_version=case.fixture_version,
        model_identity=getattr(adapter, "model", None),
        seed=config.seed,
        config=config,
        candidates=archive,
        generations=summaries,
        ranking=order,
        best_candidate=best,
        candidate_flip_count=sum(
            item.candidate.classification == "candidate_decision_flip"
            for item in archive
        ),
        accounting={
            "candidate_evaluations": len(archive),
            "generation_attempts": total_attempts,
            "generation_rejections": total_rejected,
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
        termination_reason=termination,
    )


def save_genetic_search(result: GeneticResult, path: str | Path) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(result.model_dump_json(indent=2) + "\n")
