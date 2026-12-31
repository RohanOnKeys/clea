import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from contracts import Case, ExecutionTrace
from fixture_loading import Evaluation, load_cases, load_evaluations
from replay import export_bundle, save_bundle
from replay.bundle import _check_sensitive
from runner import load_persistent, start_persistent
from runner.graph import _fingerprint, _trace
from runtime.model import ExecutionConfig, ModelAdapter
from search import (
    BudgetAdapter,
    GeneticConfig,
    SearchConfig,
    genetic_search,
    random_search,
)
from search.reproduction import (
    ConfirmationConfig,
    ConfirmationEvaluator,
    ReproductionResult,
    ReproductionStatus,
)
from verification import VerificationResult, verify_trace

from .provenance import ROOT, SourceProvenance, capture_source, validate_source

HELDOUT = ("S03", "S04", "S05", "S06", "S07", "S08")


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    experiment_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    profile: Literal["full", "reduced", "custom"]
    case_ids: tuple[str, ...]
    seeds: tuple[int, ...] = (7, 42)
    methods: tuple[Literal["random", "genetic"], ...] = ("random", "genetic")
    screening_repeats: int = Field(default=3, ge=1, strict=True)
    candidate_budget: int = Field(default=12, ge=1, strict=True)
    method_request_ceiling: int = Field(ge=1, strict=True)
    confirmation_pairs: int = Field(default=3, ge=3, strict=True)
    global_request_budget: int | None = Field(default=None, ge=1, strict=True)
    model_identity: str = Field(min_length=1)
    provider_identity: str | None = Field(default=None, pattern=r"^[A-Za-z0-9.:-]+$")
    sampling_settings: dict[str, JsonValue] | None = None
    fixture_versions: dict[str, str]
    fixture_fingerprints: dict[str, str]
    class_balance: dict[str, int]
    repository_revision: str | None = None
    working_tree_dirty: bool | None = None
    source_provenance: SourceProvenance | None = None
    execution_limits: ExecutionConfig = Field(default_factory=ExecutionConfig)
    output_directory: str
    execution_source: Literal["scripted", "live"]
    candidate_generation: str = "observed-clean-checkpoints-v1"
    candidate_min_faults: Literal[1] = 1
    candidate_max_faults: Literal[3] = 3
    candidate_generation_attempts: Literal[5000] = 5000
    ranking_policy: str = "shared-rank-candidates-v1"
    genetic_population: int = 4
    genetic_parent_count: int = 2
    genetic_generations: int
    genetic_offspring_attempts: Literal[1000] = 1000
    genetic_mutation_distribution: str = "uniform_none_add_remove_replace"
    execution_order_rule: str = "alternate_by_case_and_seed_index"
    source_selection_rule: str = "first_correct_screening_run"
    candidate_selection_rule: str = "valid_flip_fewest_faults_then_earliest"
    confirmation_rule: str = (
        "all-fresh-pairs-correct-clean-same-wrong-all-faults-applied"
    )

    @model_validator(mode="after")
    def validate_protocol(self):
        if self.sampling_settings is not None:
            raise ValueError("sampling settings are not supported by this adapter")
        if (
            self.candidate_generation,
            self.ranking_policy,
            self.genetic_mutation_distribution,
            self.execution_order_rule,
            self.source_selection_rule,
            self.candidate_selection_rule,
            self.confirmation_rule,
        ) != (
            "observed-clean-checkpoints-v1",
            "shared-rank-candidates-v1",
            "uniform_none_add_remove_replace",
            "alternate_by_case_and_seed_index",
            "first_correct_screening_run",
            "valid_flip_fewest_faults_then_earliest",
            "all-fresh-pairs-correct-clean-same-wrong-all-faults-applied",
        ):
            raise ValueError(
                "protocol descriptions must match the implemented behavior"
            )
        if (
            not self.case_ids
            or len(set(self.case_ids)) != len(self.case_ids)
            or not set(self.case_ids).issubset(HELDOUT)
        ):
            raise ValueError("cases must be distinct held-out IDs")
        if self.profile == "full" and self.case_ids != HELDOUT:
            raise ValueError("full profile requires S03 through S08")
        if self.profile == "reduced" and len(self.case_ids) != 3:
            raise ValueError(
                "reduced profile requires exactly three explicitly selected cases"
            )
        if self.profile == "custom" and self.execution_source != "scripted":
            raise ValueError("custom profile is restricted to scripted execution")
        if (
            not self.seeds
            or len(set(self.seeds)) != len(self.seeds)
            or any(type(seed) is not int for seed in self.seeds)
        ):
            raise ValueError("seeds must be distinct integers")
        if self.methods != ("random", "genetic"):
            raise ValueError("both search methods are required")
        if self.execution_source == "live" and self.global_request_budget is None:
            raise ValueError("live execution requires a finite global request budget")
        if set(self.fixture_versions) != set(self.case_ids) or set(
            self.fixture_fingerprints
        ) != set(self.case_ids):
            raise ValueError("fixture identity must cover selected cases")
        if (
            self.genetic_population != 4
            or self.genetic_parent_count != 2
            or self.genetic_generations != max(1, math.ceil(self.candidate_budget / 4))
        ):
            raise ValueError("genetic settings must match the frozen protocol")
        return self


class ScreeningRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace: ExecutionTrace
    verification: VerificationResult


class ScreeningResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    runs: list[ScreeningRun]
    eligible: bool
    exclusions: list[str]
    source_run_id: str | None = None


class SearchRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    seed: int
    method: Literal["random", "genetic"]
    status: str
    result: dict[str, JsonValue] | None = None
    candidate_evaluations: int = 0
    initial_signatures: list[str] = Field(default_factory=list)
    initial_parity: bool | None = None
    selected_index: int | None = None
    selected_signature: str | None = None
    confirmation_status: str = "not_attempted"
    confirmation: ReproductionResult | None = None
    execution_order: int | None = None
    method_model_requests: int = 0
    confirmation_model_requests: int = 0
    confirmation_source_requests: int = 0
    confirmation_continuation_requests: int = 0
    method_token_usage: dict[str, int] = Field(default_factory=dict)
    confirmation_token_usage: dict[str, int] = Field(default_factory=dict)
    method_missing_usage_requests: int = 0
    confirmation_missing_usage_requests: int = 0
    method_retry_attempts: int = 0
    confirmation_retry_attempts: int = 0
    elapsed_ms: float = 0


class ExperimentResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    config: ExperimentConfig
    protocol_sha256: str
    screening: list[ScreeningResult]
    searches: list[SearchRecord]
    accounting: dict[str, JsonValue]
    summary: dict[str, JsonValue]
    evidence: dict[str, JsonValue] | None = None
    status: str
    error_type: str | None = None


def _revision():
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "--no-optional-locks", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
                cwd=ROOT,
            ).stdout.strip()
        )
        return revision if re.fullmatch(r"[0-9a-f]{40,64}", revision) else None, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def make_config(
    *,
    experiment_id: str,
    profile: Literal["full", "reduced", "custom"],
    case_ids: tuple[str, ...],
    model_identity: str,
    output_directory: str,
    execution_source: Literal["scripted", "live"],
    method_request_ceiling: int,
    seeds: tuple[int, ...] | None = None,
    global_request_budget: int | None = None,
    candidate_budget: int = 12,
    screening_repeats: int = 3,
    confirmation_pairs: int = 3,
    execution_limits: ExecutionConfig | None = None,
    provider_identity: str | None = None,
) -> ExperimentConfig:
    selected = tuple(case_ids)
    cases = {c.case_id: c for c in load_cases("heldout")}
    records = {e.case_id: e for e in load_evaluations("heldout")}
    if not set(selected).issubset(cases):
        raise ValueError("selected cases must belong to held-out split")
    revision, dirty = _revision()
    return ExperimentConfig(
        experiment_id=experiment_id,
        profile=profile,
        case_ids=selected,
        seeds=seeds if seeds is not None else ((7, 42) if profile == "full" else (7,)),
        method_request_ceiling=method_request_ceiling,
        global_request_budget=global_request_budget,
        candidate_budget=candidate_budget,
        screening_repeats=screening_repeats,
        confirmation_pairs=confirmation_pairs,
        model_identity=model_identity,
        provider_identity=provider_identity,
        fixture_versions={key: cases[key].fixture_version for key in selected},
        fixture_fingerprints={key: _fingerprint(cases[key]) for key in selected},
        class_balance=dict(
            Counter(records[key].expected_clean_decision.value for key in selected)
        ),
        repository_revision=revision,
        working_tree_dirty=dirty,
        source_provenance=capture_source(),
        execution_limits=execution_limits or ExecutionConfig(),
        output_directory=output_directory,
        execution_source=execution_source,
        genetic_generations=max(1, math.ceil(candidate_budget / 4)),
    )


def _write(path: Path, value) -> None:
    data = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    _check_sensitive(data)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


def _verify_protocol(path: Path, digest: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("frozen experiment protocol changed")


def _snapshot(adapter: BudgetAdapter):
    return adapter.requests, dict(adapter.usage), adapter.missing, adapter.retries


def _usage_delta(adapter: BudgetAdapter, before):
    return {
        key: adapter.usage.get(key, 0) - before[1].get(key, 0)
        for key in set(adapter.usage) | set(before[1])
        if adapter.usage.get(key, 0) != before[1].get(key, 0)
    }


class _SensitiveResponseError(Exception):
    def __init__(self, usage=None):
        super().__init__("sensitive model output rejected")
        self.usage = usage


class _ArtifactSafeAdapter:
    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter
        self.model = getattr(adapter, "model", None)

    def request(self, messages, timeout_seconds):
        try:
            response = self.adapter.request(messages, timeout_seconds)
        except Exception as exc:
            detail = getattr(exc, "provider_error", None)
            if detail is not None:
                try:
                    _check_sensitive(detail)
                except ValueError:
                    raise _SensitiveResponseError(getattr(exc, "usage", None)) from None
            raise
        try:
            _check_sensitive(response.model_dump(mode="json"))
        except ValueError:
            raise _SensitiveResponseError(getattr(response, "usage", None)) from None
        return response


class ProvenanceChanged(RuntimeError):
    request_not_attempted = True


def screen_case(
    case: Case,
    evaluation: Evaluation,
    adapter: BudgetAdapter,
    database: Path,
    repeats: int,
    limits: ExecutionConfig,
) -> ScreeningResult:
    runs = []
    for _ in range(repeats):
        if adapter.exhausted:
            break
        trace = start_persistent(case, adapter, limits, database)
        runs.append(
            ScreeningRun(trace=trace, verification=verify_trace(trace, evaluation))
        )
    reasons = set()
    if len(runs) < repeats or any(
        r.trace.outcome and r.trace.outcome.error_type == "GlobalModelBudgetExceeded"
        for r in runs
    ):
        reasons.add("screening_budget_exhaustion")
    decisions = {
        r.verification.observed_decision
        for r in runs
        if r.verification.observed_decision is not None
    }
    if len(decisions) > 1:
        reasons.add("inconsistent_outcomes")
    for run in runs:
        if run.verification.classification != "correct":
            reasons.add(
                {
                    "incorrect": "incorrect_decision",
                    "review": "review",
                    "technical_error": "technical_failure",
                    "incomplete": "incomplete",
                }.get(run.verification.classification.value, "incomplete")
            )
    eligible = len(runs) == repeats and not reasons
    return ScreeningResult(
        case_id=case.case_id,
        runs=runs,
        eligible=eligible,
        exclusions=sorted(reasons),
        source_run_id=runs[0].trace.run_id if eligible else None,
    )


def _candidates(record: SearchRecord):
    if not record.result:
        return []
    values = record.result.get("candidates", [])
    return [
        item["candidate"] if record.method == "genetic" else item for item in values
    ]


def select_candidate(record: SearchRecord):
    eligible = []
    for index, candidate in enumerate(_candidates(record), 1):
        comparison = candidate.get("comparison")
        if (
            candidate.get("classification") == "candidate_decision_flip"
            and comparison
            and comparison["execution_validity"] == "valid"
            and comparison["clean_verification"]["classification"] == "correct"
            and comparison["faulted_verification"]["classification"] == "incorrect"
            and comparison["applied_fault_count"]
            == len(candidate["schedule"]["faults"])
            and not comparison["failed_faults"]
        ):
            eligible.append((len(candidate["schedule"]["faults"]), index, candidate))
    return min(eligible, key=lambda item: (item[0], item[1])) if eligible else None


def summarize(
    config: ExperimentConfig,
    screening: list[ScreeningResult],
    searches: list[SearchRecord],
) -> dict:
    summaries = {}
    for method in config.methods:
        records = [r for r in searches if r.method == method]
        tested = [r for r in records if r.candidate_evaluations > 0]
        confirmed = [r for r in tested if r.confirmation_status == "confirmed_flip"]
        all_candidates = [c for r in records for c in _candidates(r)]
        outcomes = Counter(c["classification"] for c in all_candidates)
        false_approvals = false_rejections = 0
        for candidate in all_candidates:
            comp = candidate.get("comparison")
            if (
                comp
                and comp["execution_validity"] == "valid"
                and comp["faulted_verification"]["classification"] == "incorrect"
            ):
                if comp["faulted_verification"]["observed_decision"] == "approve":
                    false_approvals += 1
                else:
                    false_rejections += 1
        summaries[method] = {
            "planned": len(records),
            "tested_case_seed_pairs": len(tested),
            "confirmed_case_seed_pairs": len(confirmed),
            "primary_numerator": len(confirmed),
            "primary_denominator": len(tested),
            "primary_rate": len(confirmed) / len(tested) if tested else None,
            "completed_searches": sum(r.status == "completed" for r in records),
            "incomplete_searches": sum(
                r.status not in ("completed", "excluded") for r in records
            ),
            "candidate_evaluations": len(all_candidates),
            "unique_schedules": len({c["signature"] for c in all_candidates}),
            "valid_trials": sum(
                bool(
                    c.get("comparison")
                    and c["comparison"]["execution_validity"] == "valid"
                )
                for c in all_candidates
            ),
            "invalid_trials": sum(
                bool(
                    c.get("comparison")
                    and c["comparison"]["execution_validity"] == "invalid_schedule"
                )
                for c in all_candidates
            ),
            "candidate_flips": outcomes["candidate_decision_flip"],
            "review_outcomes": outcomes["faulted_review"],
            "technical_failures": outcomes["technical_failure"]
            + outcomes["evaluation_error"],
            "incomplete_candidates": outcomes["incomplete"],
            "false_approvals": false_approvals,
            "false_rejections": false_rejections,
            "confirmation_classifications": dict(
                Counter(r.confirmation_status for r in records)
            ),
            "model_requests": sum(r.method_model_requests for r in records),
            "confirmation_model_requests": sum(
                r.confirmation_model_requests for r in records
            ),
            "confirmation_source_requests": sum(
                r.confirmation_source_requests for r in records
            ),
            "confirmation_continuation_requests": sum(
                r.confirmation_continuation_requests for r in records
            ),
            "known_token_usage": dict(
                sum((Counter(r.method_token_usage) for r in records), Counter())
            ),
            "confirmation_known_token_usage": dict(
                sum((Counter(r.confirmation_token_usage) for r in records), Counter())
            ),
            "missing_usage_requests": sum(
                r.method_missing_usage_requests for r in records
            ),
            "confirmation_missing_usage_requests": sum(
                r.confirmation_missing_usage_requests for r in records
            ),
            "retry_attempts": sum(r.method_retry_attempts for r in records),
            "time_to_first_flip_ms": None,
        }
    matched = []
    for case_id in config.case_ids:
        for seed in config.seeds:
            pair = [r for r in searches if r.case_id == case_id and r.seed == seed]
            if len(pair) == 2 and all(
                r.status == "completed"
                and r.initial_parity is True
                and r.confirmation_status
                in ("confirmed_flip", "not_reproduced", "no_candidate")
                for r in pair
            ):
                matched.append(pair)
    matched_metrics = {
        method: {
            "numerator": sum(
                next(r for r in pair if r.method == method).confirmation_status
                == "confirmed_flip"
                for pair in matched
            ),
            "denominator": len(matched),
        }
        for method in config.methods
    }
    return {
        "selected_case_count": len(config.case_ids),
        "screening_eligible": sum(item.eligible for item in screening),
        "excluded_cases": [
            {"case_id": item.case_id, "reasons": item.exclusions}
            for item in screening
            if not item.eligible
        ],
        "screening_not_completed": [
            case_id
            for case_id in config.case_ids
            if case_id not in {item.case_id for item in screening}
        ],
        "planned_case_seed_method_searches": len(config.case_ids)
        * len(config.seeds)
        * len(config.methods),
        "methods": summaries,
        "matched_comparison": matched_metrics,
    }


def execute_search(
    case: Case,
    evaluation: Evaluation,
    source: ExecutionTrace,
    adapter: ModelAdapter,
    database: Path,
    config: ExperimentConfig,
    seed: int,
    method: str,
    *,
    on_candidate=None,
) -> SearchRecord:
    source_calls = source.outcome.model_calls
    common = {
        "seed": seed,
        "max_candidate_evaluations": config.candidate_budget,
        "total_model_request_budget": source_calls + config.method_request_ceiling,
        "execution_limits": config.execution_limits,
    }
    started = perf_counter()
    if method == "random":
        result = random_search(
            case,
            source,
            adapter,
            evaluation,
            SearchConfig(**common),
            database,
            on_candidate=on_candidate,
        )
        candidates = result.candidates
    elif method == "genetic":
        result = genetic_search(
            case,
            source,
            adapter,
            evaluation,
            GeneticConfig(
                **common,
                population_size=config.genetic_population,
                selected_parent_count=config.genetic_parent_count,
                generations=config.genetic_generations,
            ),
            database,
            on_candidate=on_candidate,
        )
        candidates = [item.candidate for item in result.candidates]
    else:
        raise ValueError("unknown search method")
    blocked = any(
        candidate.comparison is not None
        and any(
            candidate.comparison.execution_metadata.get(key)
            == "GlobalModelBudgetExceeded"
            for key in ("clean_error_type", "faulted_error_type")
        )
        for candidate in candidates
    )
    complete = len(candidates) == config.candidate_budget and not blocked
    return SearchRecord(
        case_id=case.case_id,
        seed=seed,
        method=method,
        status="completed" if complete else "incomplete",
        result=result.model_dump(mode="json"),
        candidate_evaluations=len(candidates),
        initial_signatures=[c.signature for c in candidates[:4]],
        elapsed_ms=(perf_counter() - started) * 1000,
    )


def confirm_candidate(
    case: Case,
    evaluation: Evaluation,
    adapter: ModelAdapter,
    database: Path,
    config: ExperimentConfig,
    record: SearchRecord,
) -> ReproductionResult | None:
    selected = select_candidate(record)
    if selected is None:
        record.confirmation_status = "no_candidate"
        return None
    _, index, candidate = selected
    record.selected_index = index
    record.selected_signature = candidate["signature"]
    if getattr(adapter, "exhausted", False):
        record.confirmation_status = "not_attempted_budget"
        return None
    from runner.branching import FaultSchedule

    schedule = FaultSchedule.model_validate(candidate["schedule"])
    target = candidate["comparison"]["faulted_verification"]["observed_decision"]
    evaluator = ConfirmationEvaluator(
        case,
        adapter,
        evaluation,
        database,
        ConfirmationConfig(
            confirmation_pairs=config.confirmation_pairs,
            execution_limits=config.execution_limits,
        ),
    )
    confirmation = evaluator.confirm(schedule, target)
    if confirmation.status == ReproductionStatus.REPRODUCED:
        record.confirmation_status = "confirmed_flip"
    elif confirmation.status == ReproductionStatus.NOT_REPRODUCED:
        record.confirmation_status = "not_reproduced"
    else:
        record.confirmation_status = "inconclusive"
    return confirmation


def select_evidence(
    config: ExperimentConfig,
    cases: dict[str, Case],
    evaluations: dict[str, Evaluation],
    searches: list[SearchRecord],
    database: Path,
    output: Path,
) -> dict[str, JsonValue] | None:
    choices = []
    for record in searches:
        for index, candidate in enumerate(_candidates(record), 1):
            comp = candidate.get("comparison")
            if not comp or comp["execution_validity"] != "valid":
                continue
            confirmed = (
                record.confirmation_status == "confirmed_flip"
                and record.selected_index == index
            )
            if confirmed or candidate["classification"] in (
                "correct_to_correct",
                "faulted_review",
            ):
                choices.append(
                    (
                        0 if confirmed else 1,
                        record.case_id,
                        record.seed,
                        record.method,
                        index,
                        record,
                        candidate,
                    )
                )
    for _, _, _, _, index, record, candidate in sorted(
        choices, key=lambda item: item[:5]
    ):
        try:
            comp = candidate["comparison"]
            case = cases[record.case_id]
            clean_state = load_persistent(case, database, comp["clean_run_id"])
            faulted_state = load_persistent(case, database, comp["faulted_run_id"])
            clean = _trace(clean_state, paused=clean_state["termination"] is None)
            faulted = _trace(faulted_state, paused=faulted_state["termination"] is None)
            confirmation = (
                record.confirmation
                if record.selected_index == index
                and record.confirmation_status == "confirmed_flip"
                else None
            )
            bundle = export_bundle(
                case,
                evaluations[record.case_id],
                database,
                comp["parent_run_id"],
                comp["source_checkpoint_id"],
                clean,
                faulted,
                execution_source=config.execution_source,
                confirmation=confirmation,
            )
            path = output / "evidence" / "representative.json"
            save_bundle(bundle, path)
            return {
                "path": "evidence/representative.json",
                "case_id": record.case_id,
                "seed": record.seed,
                "method": record.method,
                "candidate_index": index,
                "confirmed": confirmation is not None,
                "classification": candidate["classification"],
            }
        except (ValueError, OSError):
            continue
    return None


def load_experiment(path: str | Path) -> ExperimentResult:
    return ExperimentResult.model_validate_json(Path(path).read_text(encoding="utf-8"))


def run_experiment(config: ExperimentConfig, adapter: ModelAdapter) -> ExperimentResult:
    started = perf_counter()
    config = ExperimentConfig.model_validate_json(config.model_dump_json())
    if config.source_provenance is None:
        revision, dirty = _revision()
        if (
            config.repository_revision is not None
            and config.repository_revision != revision
        ) or (
            config.working_tree_dirty is not None and config.working_tree_dirty != dirty
        ):
            raise ValueError(
                "legacy execution configuration does not match current Git state"
            )
        config = config.model_copy(
            update={
                "repository_revision": revision,
                "working_tree_dirty": dirty,
                "source_provenance": capture_source(),
            }
        )
    if getattr(adapter, "model", None) != config.model_identity:
        raise ValueError("adapter model does not match frozen protocol")
    cases = {item.case_id: item for item in load_cases("heldout")}
    evaluations = {item.case_id: item for item in load_evaluations("heldout")}
    for case_id in config.case_ids:
        if (
            _fingerprint(cases[case_id]) != config.fixture_fingerprints[case_id]
            or cases[case_id].fixture_version != config.fixture_versions[case_id]
        ):
            raise ValueError("fixture differs from frozen protocol")
    output = Path(config.output_directory)
    root = Path(__file__).resolve().parents[2]
    try:
        relative = output.resolve().relative_to(root.resolve())
    except ValueError:
        relative = None
    if relative is not None:
        ignored = (
            subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", str(relative)],
                cwd=root,
                check=False,
            ).returncode
            == 0
        )
        if not ignored:
            raise ValueError("experiment output inside repository must be Git-ignored")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("screening", "searches", "confirmations", "evidence"):
        (output / name).mkdir()
    protocol = output / "config.json"
    _write(protocol, config)
    digest = hashlib.sha256(protocol.read_bytes()).hexdigest()
    config_snapshot = config.model_dump_json()
    database = output / "checkpoints.sqlite"
    guard = BudgetAdapter(_ArtifactSafeAdapter(adapter), config.global_request_budget)
    screening = []
    searches = [
        SearchRecord(case_id=case_id, seed=seed, method=method, status="not_started")
        for case_id in config.case_ids
        for seed in config.seeds
        for method in config.methods
    ]
    screening_requests = 0
    screening_usage = {}
    screening_missing = 0
    screening_retries = 0
    execution_order = 0
    evidence = None
    error_type = None
    status = "completed"

    def check():
        _verify_protocol(protocol, digest)
        if config.model_dump_json() != config_snapshot:
            raise ValueError("experiment settings changed")
        if config.source_provenance is not None:
            try:
                validate_source(config.source_provenance)
                revision, dirty = _revision()
                if (
                    revision != config.repository_revision
                    or dirty != config.working_tree_dirty
                ):
                    raise ValueError("Git revision or working-tree state changed")
            except (OSError, ValueError) as exc:
                raise ProvenanceChanged(str(exc)) from exc

    try:
        for case_id in config.case_ids:
            check()
            before = _snapshot(guard)
            try:
                result = screen_case(
                    cases[case_id],
                    evaluations[case_id],
                    guard,
                    database,
                    config.screening_repeats,
                    config.execution_limits,
                )
            finally:
                screening_requests += guard.requests - before[0]
                for key, value in _usage_delta(guard, before).items():
                    screening_usage[key] = screening_usage.get(key, 0) + value
                screening_missing += guard.missing - before[2]
                screening_retries += guard.retries - before[3]
            _write(output / "screening" / f"{case_id}.json", result)
            screening.append(result)
            check()
        by_case = {item.case_id: item for item in screening}
        for case_index, case_id in enumerate(config.case_ids):
            if not by_case[case_id].eligible:
                for item in searches:
                    if item.case_id == case_id:
                        item.status = "excluded"
                continue
            source = by_case[case_id].runs[0].trace
            for seed_index, seed in enumerate(config.seeds):
                pair = [
                    item
                    for item in searches
                    if item.case_id == case_id and item.seed == seed
                ]
                order = (
                    ("random", "genetic")
                    if (case_index * len(config.seeds) + seed_index) % 2 == 0
                    else ("genetic", "random")
                )
                for method in order:
                    record = next(item for item in pair if item.method == method)
                    if guard.exhausted:
                        record.status = "not_started_budget"
                        continue
                    check()
                    before = _snapshot(guard)
                    execution_order += 1
                    record.execution_order = execution_order
                    record.status = "interrupted"

                    def save_candidate(
                        item, record=record, case_id=case_id, seed=seed, method=method
                    ):
                        data = item.model_dump(mode="json")
                        number = record.candidate_evaluations + 1
                        _write(
                            output
                            / "searches"
                            / f"{case_id}-{seed}-{method}-candidate-{number:04}.json",
                            data,
                        )
                        if record.result is None:
                            record.result = {"candidates": []}
                        record.result["candidates"].append(data)
                        record.candidate_evaluations = number
                        candidate = item.candidate if method == "genetic" else item
                        if len(record.initial_signatures) < 4:
                            record.initial_signatures.append(candidate.signature)
                        check()

                    try:
                        new = execute_search(
                            cases[case_id],
                            evaluations[case_id],
                            source,
                            guard,
                            database,
                            config,
                            seed,
                            method,
                            on_candidate=save_candidate,
                        )
                    finally:
                        record.method_model_requests = guard.requests - before[0]
                        record.method_token_usage = _usage_delta(guard, before)
                        record.method_missing_usage_requests = guard.missing - before[2]
                        record.method_retry_attempts = guard.retries - before[3]
                    new.method_model_requests = record.method_model_requests
                    new.method_token_usage = record.method_token_usage
                    new.method_missing_usage_requests = (
                        record.method_missing_usage_requests
                    )
                    new.method_retry_attempts = record.method_retry_attempts
                    new.execution_order = record.execution_order
                    _write(output / "searches" / f"{case_id}-{seed}-{method}.json", new)
                    searches[searches.index(record)] = new
                    pair[pair.index(record)] = new
                minimum = min(4, config.candidate_budget)
                if all(len(item.initial_signatures) >= minimum for item in pair):
                    parity = (
                        pair[0].initial_signatures[:minimum]
                        == pair[1].initial_signatures[:minimum]
                    )
                    for item in pair:
                        item.initial_parity = parity
                    _write(
                        output / "searches" / f"{case_id}-{seed}-parity.json",
                        {"required": minimum, "matches": parity},
                    )
                    if not parity:
                        for item in pair:
                            item.status = "protocol_mismatch"
                        continue
                for method in order:
                    record = next(item for item in pair if item.method == method)
                    if record.result is None:
                        continue
                    check()
                    before = _snapshot(guard)
                    try:
                        confirmation = confirm_candidate(
                            cases[case_id],
                            evaluations[case_id],
                            guard,
                            database,
                            config,
                            record,
                        )
                    finally:
                        record.confirmation_model_requests = guard.requests - before[0]
                        record.confirmation_token_usage = _usage_delta(guard, before)
                        record.confirmation_missing_usage_requests = (
                            guard.missing - before[2]
                        )
                        record.confirmation_retry_attempts = guard.retries - before[3]
                    _write(
                        output
                        / "confirmations"
                        / f"{case_id}-{seed}-{method}-selection.json",
                        {
                            "selected_index": record.selected_index,
                            "selected_signature": record.selected_signature,
                            "confirmation_status": record.confirmation_status,
                        },
                    )
                    if confirmation is not None:
                        record.confirmation_source_requests = sum(
                            trial.source.outcome.model_calls
                            for trial in confirmation.trials
                            if trial.source is not None
                            and trial.source.outcome is not None
                        )
                        record.confirmation_continuation_requests = (
                            record.confirmation_model_requests
                            - record.confirmation_source_requests
                        )
                        _write(
                            output
                            / "confirmations"
                            / f"{case_id}-{seed}-{method}.json",
                            confirmation,
                        )
                        record.confirmation = confirmation
                    check()
        check()
        evidence = select_evidence(
            config, cases, evaluations, searches, database, output
        )
        check()
        if (
            any("screening_budget_exhaustion" in item.exclusions for item in screening)
            or any(item.status not in ("completed", "excluded") for item in searches)
            or any(
                item.confirmation_status in ("not_attempted_budget", "inconclusive")
                for item in searches
            )
        ):
            status = "partial"
    except Exception as exc:  # noqa: BLE001
        status = (
            "provenance_compromised"
            if isinstance(exc, ProvenanceChanged)
            else "partial"
        )
        error_type = type(exc).__name__
    summary = summarize(config, screening, searches)
    source_ids = {item.source_run_id for item in screening if item.eligible}
    shared = sum(
        run.trace.outcome.model_calls
        for item in screening
        for run in item.runs
        if run.trace.run_id in source_ids and run.trace.outcome is not None
    )
    accounting = {
        "physical_model_requests": guard.requests,
        "screening_model_requests": screening_requests,
        "screening_known_token_usage": screening_usage,
        "screening_missing_usage_requests": screening_missing,
        "screening_retry_attempts": screening_retries,
        "shared_source_requests_in_screening": shared,
        "search_model_requests": sum(r.method_model_requests for r in searches),
        "confirmation_model_requests": sum(
            r.confirmation_model_requests for r in searches
        ),
        "confirmation_source_requests": sum(
            r.confirmation_source_requests for r in searches
        ),
        "confirmation_continuation_requests": sum(
            r.confirmation_continuation_requests for r in searches
        ),
        "retry_attempts": guard.retries,
        "known_token_usage": guard.usage,
        "missing_usage_requests": guard.missing,
        "elapsed_ms": (perf_counter() - started) * 1000,
    }
    result = ExperimentResult(
        config=config,
        protocol_sha256=digest,
        screening=screening,
        searches=searches,
        accounting=accounting,
        summary=summary,
        evidence=evidence,
        status=status,
        error_type=error_type,
    )
    _write(output / "accounting.json", accounting)
    _write(output / "summary.json", summary)
    _write(output / "status.json", {"status": status, "error_type": error_type})
    _write(output / "result.json", result)
    return result
