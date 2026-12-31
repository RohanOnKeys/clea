import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from contracts import ExecutionTrace, Outcome
from experiments import ExperimentResult, load_experiment
from fixture_loading import load_cases, load_evaluations
from replay import EvidenceBundle, ReplayResult, compare_replay, playback
from replay import load_bundle as _read_bundle
from replay.bundle import _check_sensitive
from runner.branching import _schedule, compare_branches
from runner.graph import _fingerprint
from safeguards import MitigationResult
from safeguards import load_mitigation as _read_mitigation
from search.genetic import GeneticResult
from search.random_search import CandidateResult, SearchResult, schedule_signature
from search.reduction import ReductionResult
from search.reproduction import ReproductionResult, subset_signature
from verification import verify_trace

TOOLS = ("read_application", "get_policy_index", "get_policy_version")
OPERATIONS = ("stale_lookup", "value_corruption", "missing_field", "reordered_search")


def _safe_reference(value):
    return (
        isinstance(value, str)
        and bool(value)
        and "\\" not in value
        and ":" not in value
        and not value.startswith("/")
        and ".." not in value.split("/")
    )


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    case_id: str
    seed: int
    method: Literal["random", "genetic"]
    index: int
    candidate: CandidateResult
    confirmation: str | None = None


class MatrixCell(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str
    operation: str
    status: Literal["available", "untested", "unsupported", "attempted_invalid"]
    attempted: int = 0
    applied: int = 0
    valid: int = 0
    wrong: int = 0
    correct: int = 0
    review: int = 0
    invalid_or_incomplete: int = 0
    technical_failures: int = 0
    error_rate: float | None = None
    trial_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_counts(self):
        if (
            min(
                self.attempted,
                self.applied,
                self.valid,
                self.wrong,
                self.correct,
                self.review,
                self.invalid_or_incomplete,
                self.technical_failures,
            )
            < 0
        ):
            raise ValueError("negative matrix count")
        if (
            self.valid != self.wrong + self.correct + self.review
            or self.attempted
            != self.valid + self.invalid_or_incomplete + self.technical_failures
        ):
            raise ValueError("matrix counts do not reconcile")
        if (
            self.applied > self.attempted
            or self.valid > self.applied
            or len(self.trial_ids) != self.attempted
        ):
            raise ValueError("matrix trial accounting is inconsistent")
        if self.error_rate != (self.wrong / self.valid if self.valid else None):
            raise ValueError("matrix rate is inconsistent")
        if (
            (self.valid and self.status != "available")
            or (
                self.attempted and not self.valid and self.status != "attempted_invalid"
            )
            or (not self.attempted and self.status not in ("untested", "unsupported"))
        ):
            raise ValueError("matrix availability status is inconsistent")
        return self


class AnalyticsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["1"] = "1"
    experiment_overview: dict[str, JsonValue]
    search_comparison: dict[str, JsonValue]
    fragility_matrix: list[MatrixCell]
    multi_fault: list[dict[str, JsonValue]]
    human_impact: dict[str, JsonValue]
    reductions: list[dict[str, JsonValue]]
    mitigations: list[dict[str, JsonValue]]
    execution_accounting: dict[str, JsonValue]
    evidence: list[dict[str, JsonValue]]
    trial_timeline: list[dict[str, JsonValue]]
    limitations: list[str]
    warnings: list[str]

    @model_validator(mode="after")
    def validate_totals(self):
        trial_ids = [item.get("trial_id") for item in self.trial_timeline]
        if len(set(trial_ids)) != len(trial_ids) or self.experiment_overview.get(
            "candidate_evaluations"
        ) != len(trial_ids):
            raise ValueError("analytics trial identities or count do not reconcile")
        if sum(cell.attempted for cell in self.fragility_matrix) + len(
            self.multi_fault
        ) != len(trial_ids):
            raise ValueError("single- and multi-fault counts do not reconcile")
        classified_ids = [
            identifier
            for cell in self.fragility_matrix
            for identifier in cell.trial_ids
        ]
        classified_ids.extend(item.get("trial_id") for item in self.multi_fault)
        if len(set(classified_ids)) != len(classified_ids) or set(
            classified_ids
        ) != set(trial_ids):
            raise ValueError("analytics trial provenance does not reconcile")
        if self.experiment_overview.get("valid_comparisons") != self.human_impact.get(
            "valid_comparisons"
        ):
            raise ValueError("analytics comparison totals do not reconcile")
        if self.experiment_overview.get(
            "valid_comparisons", 0
        ) + self.experiment_overview.get(
            "invalid_or_incomplete", 0
        ) + self.experiment_overview.get("technical_failures", 0) != len(trial_ids):
            raise ValueError("analytics outcome totals do not reconcile")
        if {(cell.tool, cell.operation) for cell in self.fragility_matrix} != {
            (tool, operation) for tool in TOOLS for operation in OPERATIONS
        } or len(self.fragility_matrix) != len(TOOLS) * len(OPERATIONS):
            raise ValueError("analytics fragility matrix is incomplete or duplicated")
        for section in [
            self.experiment_overview,
            *self.reductions,
            *self.mitigations,
            *self.evidence,
        ]:
            ref = section.get("reference")
            if ref is not None and not _safe_reference(ref):
                raise ValueError("invalid analytics artifact reference")
        from .integrity import validate_report

        validate_report(self)
        if any(
            section.get("reference") is None
            for section in [
                self.experiment_overview,
                *self.reductions,
                *self.mitigations,
                *self.evidence,
            ]
        ):
            warning = "Some aggregates cannot be independently revalidated without their underlying artifact references."
            if warning not in self.warnings:
                self.warnings.append(warning)
        return self


def _fixtures():
    cases = {
        c.case_id: c for split in ("development", "heldout") for c in load_cases(split)
    }
    evaluations = {
        e.case_id: e
        for split in ("development", "heldout")
        for e in load_evaluations(split)
    }
    return cases, evaluations


def _check_fixture(case, evaluation):
    cases, evaluations = _fixtures()
    if (
        case.case_id not in cases
        or cases[case.case_id] != case
        or evaluations[case.case_id] != evaluation
    ):
        raise ValueError(
            "evidence case or evaluation does not match the fixture library"
        )


def load_bundle(path: str | Path) -> EvidenceBundle:
    result = _read_bundle(path)
    _check_fixture(result.payload.case, result.payload.evaluation)
    return result


def _check_mitigation(result: MitigationResult) -> MitigationResult:
    result = MitigationResult.model_validate_json(result.model_dump_json())
    _check_fixture(result.case, result.evaluation)
    seen = set()
    for reproduction, guarded in ((result.unguarded, False), (result.guarded, True)):
        _check_confirmation(reproduction)
        if reproduction.execution_limits != result.execution_limits:
            raise ValueError("mitigation execution settings differ")
        for trial in reproduction.trials:
            for trace in (trial.source, trial.clean, trial.faulted):
                if trace:
                    if trace.run_id in seen:
                        raise ValueError("duplicate mitigation run identity")
                    seen.add(trace.run_id)
            for trace in (trial.clean, trial.faulted):
                if trace:
                    guard = trace.metadata.get("safeguard_config")
                    if (
                        guarded and guard != result.safeguard.model_dump(mode="json")
                    ) or (not guarded and guard is not None):
                        raise ValueError(
                            "mitigation trace safeguard configuration mismatch"
                        )
    return result


def load_mitigation(path: str | Path) -> MitigationResult:
    return _check_mitigation(_read_mitigation(path))


def _check_candidate(candidate: CandidateResult, case_id: str, version: str):
    _schedule(candidate.schedule)
    if candidate.signature != schedule_signature(candidate.schedule):
        raise ValueError("candidate signature does not match schedule")
    comp = candidate.comparison
    if comp is None:
        return
    if (
        comp.case_id != case_id
        or comp.fixture_version != version
        or comp.source_checkpoint_id != candidate.source_checkpoint_id
        or comp.proposed_fault_count != len(candidate.schedule.faults)
        or comp.applied_fault_count > comp.proposed_fault_count
        or candidate.classification != comp.decision_comparison
        or comp.clean_run_id == comp.faulted_run_id
    ):
        raise ValueError("candidate comparison is inconsistent")
    _, evaluations = _fixtures()
    for run_id, verification in (
        (comp.clean_run_id, comp.clean_verification),
        (comp.faulted_run_id, comp.faulted_verification),
    ):
        if (
            verification.run_id != run_id
            or verification.case_id != case_id
            or verification.fixture_version != version
        ):
            raise ValueError("candidate verifier identity mismatch")
        which = "clean" if run_id == comp.clean_run_id else "faulted"
        check_trace = ExecutionTrace(
            run_id=run_id,
            case_id=case_id,
            outcome=Outcome(
                decision=verification.observed_decision,
                cited_policy=verification.cited_policy,
                error_type=comp.execution_metadata.get(f"{which}_error_type"),
            ),
            metadata={"fixture_version": version},
        )
        if verify_trace(check_trace, evaluations[case_id]) != verification:
            raise ValueError("candidate verification contradicts authoritative facts")
    labels = (
        comp.clean_verification.classification,
        comp.faulted_verification.classification,
    )
    if "technical_error" in labels:
        expected_decision, expected_validity = "technical_failure", "technical_failure"
    elif "incomplete" in labels:
        expected_decision, expected_validity = "incomplete", "incomplete"
    elif labels[0] != "correct":
        expected_decision = "incorrect_clean_baseline"
        expected_validity = "invalid_schedule" if comp.failed_faults else "valid"
    elif comp.failed_faults:
        expected_decision, expected_validity = (
            "invalid_or_partially_applied_schedule",
            "invalid_schedule",
        )
    elif labels[1] == "review":
        expected_decision, expected_validity = "faulted_review", "valid"
    elif labels[1] == "incorrect":
        expected_decision, expected_validity = "candidate_decision_flip", "valid"
    else:
        expected_decision, expected_validity = "correct_to_correct", "valid"
    if (
        comp.decision_comparison != expected_decision
        or comp.execution_validity != expected_validity
    ):
        raise ValueError("candidate classification contradicts verification")
    if (
        expected_validity == "valid"
        and comp.applied_fault_count != comp.proposed_fault_count
    ):
        raise ValueError("valid comparison does not apply all intended faults")


def load_candidate(
    path: str | Path, case_id: str, fixture_version: str
) -> CandidateResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = CandidateResult.model_validate(data.get("candidate", data))
    _check_candidate(candidate, case_id, fixture_version)
    return candidate


def load_search(path: str | Path) -> SearchResult | GeneticResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    result = (
        GeneticResult.model_validate(data)
        if data.get("method") == "seeded_genetic"
        else SearchResult.model_validate(data)
    )
    cases, _ = _fixtures()
    if (
        result.case_id not in cases
        or result.fixture_version != cases[result.case_id].fixture_version
    ):
        raise ValueError("search fixture mismatch")
    seen = set()
    run_ids = set()
    for entry in result.candidates:
        item = entry.candidate if isinstance(result, GeneticResult) else entry
        _check_candidate(item, result.case_id, result.fixture_version)
        if item.signature in seen:
            raise ValueError("duplicate candidate signature")
        seen.add(item.signature)
        if item.comparison:
            model = item.comparison.execution_metadata.get("model_identity")
            if model is not None and model != result.model_identity:
                raise ValueError("search candidate model identity mismatch")
            for run in (item.comparison.clean_run_id, item.comparison.faulted_run_id):
                if run in run_ids:
                    raise ValueError("duplicate search trial identity")
                run_ids.add(run)
    return result


def _check_confirmation(result: ReproductionResult):
    cases, evaluations = _fixtures()
    if (
        result.case_id not in cases
        or result.fixture_version != cases[result.case_id].fixture_version
    ):
        raise ValueError("confirmation fixture mismatch")
    if result.signature != subset_signature(result.schedule):
        raise ValueError("confirmation signature mismatch")
    if result.schedule is not None:
        _schedule(result.schedule)
    seen = set()
    evaluation = evaluations[result.case_id]
    expected = verify_trace(
        ExecutionTrace(
            run_id="validation",
            case_id=result.case_id,
            metadata={"fixture_version": result.fixture_version},
        ),
        evaluation,
    )
    if (
        result.expected_decision != expected.expected_decision
        or result.target_decision == result.expected_decision
        or result.target_decision not in ("approve", "reject")
    ):
        raise ValueError("confirmation authoritative decision mismatch")
    for trial in result.trials:
        for trace, recorded in (
            (trial.clean, trial.clean_verification),
            (trial.faulted, trial.faulted_verification),
        ):
            if recorded is not None and trace is None:
                raise ValueError("verification lacks execution trace")
            if (
                trace is not None
                and recorded is not None
                and verify_trace(trace, evaluation) != recorded
            ):
                raise ValueError("confirmation verification mismatch")
        for trace in (trial.source, trial.clean, trial.faulted):
            if trace is not None:
                if trace.run_id in seen:
                    raise ValueError("duplicate confirmation run identity")
                seen.add(trace.run_id)
                if (
                    trace.case_id != result.case_id
                    or trace.metadata.get("fixture_version") != result.fixture_version
                ):
                    raise ValueError("confirmation trace fixture mismatch")
        if trial.comparison is not None and (
            not trial.clean
            or not trial.faulted
            or compare_branches(trial.clean, trial.faulted, evaluation)
            != trial.comparison
        ):
            raise ValueError("confirmation comparison mismatch")
    if result.status == "reproduced":
        if (
            len(result.trials) != result.confirmation_pairs
            or result.confirmation_pairs < 3
        ):
            raise ValueError("reproduced confirmation requires all fresh pairs")
        for trial in result.trials:
            if (
                trial.error_type
                or trial.source is None
                or trial.clean_verification is None
                or trial.faulted_verification is None
                or trial.clean_verification.classification != "correct"
                or trial.faulted_verification.classification != "incorrect"
                or trial.faulted_verification.observed_decision
                != result.target_decision
                or (
                    result.schedule is not None
                    and (
                        trial.comparison is None
                        or trial.comparison.execution_validity != "valid"
                        or trial.comparison.applied_fault_count
                        != len(result.schedule.faults)
                    )
                )
            ):
                raise ValueError("reproduced confirmation has an invalid trial")
    if result.status == "not_reproduced" and (
        len(result.trials) != result.confirmation_pairs
        or any(
            t.error_type
            or not t.source
            or not t.clean
            or not t.faulted
            or not t.clean_verification
            or not t.faulted_verification
            or t.clean_verification.classification != "correct"
            or t.faulted_verification.classification not in ("correct", "incorrect")
            or t.faulted_verification.observed_decision == result.target_decision
            or (
                result.schedule is not None
                and (
                    t.comparison is None
                    or t.comparison.execution_validity != "valid"
                    or t.comparison.applied_fault_count != len(result.schedule.faults)
                )
            )
            for t in result.trials
        )
    ):
        raise ValueError("not-reproduced confirmation has inconclusive trials")


def load_confirmation(path: str | Path) -> ReproductionResult:
    result = ReproductionResult.model_validate_json(
        Path(path).read_text(encoding="utf-8")
    )
    _check_confirmation(result)
    return result


def load_replay(path: str | Path, bundle: EvidenceBundle) -> ReplayResult:
    result = ReplayResult.model_validate_json(Path(path).read_text(encoding="utf-8"))
    if (
        result.bundle_id != bundle.payload.bundle_id
        or result.clean_trace.run_id == bundle.payload.clean_trace.run_id
        or result.faulted_trace.run_id == bundle.payload.faulted_trace.run_id
    ):
        raise ValueError("fresh replay identity does not match bundle")
    if (
        result.new_model_requests < 0
        or result.new_missing_usage_requests < 0
        or result.new_missing_usage_requests > result.new_model_requests
    ):
        raise ValueError("invalid fresh replay accounting")
    if (
        compare_replay(
            bundle,
            result.clean_trace,
            result.faulted_trace,
            result.verification,
            selected_schedule=result.selected_schedule,
        )
        != result.comparison
    ):
        raise ValueError("fresh replay comparison mismatch")
    return result


def _check_reduction(result: ReductionResult) -> ReductionResult:
    result = ReductionResult.model_validate_json(result.model_dump_json())
    _schedule(result.original_schedule)
    _check_confirmation(result.original_confirmation)
    if result.original_fault_count != len(result.original_schedule.faults):
        raise ValueError("original reduction count mismatch")
    if result.best_schedule is not None:
        _schedule(result.best_schedule)
        original = result.original_schedule.faults
        if (
            result.final_fault_count != len(result.best_schedule.faults)
            or [f for f in original if f in result.best_schedule.faults]
            != result.best_schedule.faults
        ):
            raise ValueError("invalid reduced schedule")
    seen_runs = set()
    for attempt in result.attempts:
        if attempt.result.signature != subset_signature(attempt.schedule):
            raise ValueError("reduction attempt mismatch")
        _check_confirmation(attempt.result)
        if not attempt.cached:
            for trial in attempt.result.trials:
                for trace in (trial.source, trial.clean, trial.faulted):
                    if trace:
                        if trace.run_id in seen_runs:
                            raise ValueError("duplicate reduction trial identity")
                        seen_runs.add(trace.run_id)
        if (
            attempt.result.case_id != result.original_confirmation.case_id
            or attempt.result.fixture_version
            != result.original_confirmation.fixture_version
            or attempt.result.model_identity
            != result.original_confirmation.model_identity
            or attempt.result.execution_limits
            != result.original_confirmation.execution_limits
            or attempt.result.confirmation_pairs != result.config.confirmation_pairs
        ):
            raise ValueError("incompatible reduction confirmation")
    if result.original_confirmation.signature != subset_signature(
        result.original_schedule
    ):
        raise ValueError("original confirmation does not match schedule")
    if result.best_schedule is not None:
        expected_ratio = (
            result.original_fault_count - result.final_fault_count
        ) / result.original_fault_count
        if result.reduction_ratio != expected_ratio or result.removed_faults != [
            f
            for f in result.original_schedule.faults
            if f not in result.best_schedule.faults
        ]:
            raise ValueError("reduction counts or removed faults do not reconcile")
        if not any(
            a.result.status == "reproduced"
            and a.result.signature == subset_signature(result.best_schedule)
            for a in result.attempts
        ):
            raise ValueError("best schedule has not been confirmed")
    elif result.removed_faults or result.reduction_ratio != 0:
        raise ValueError("unconfirmed reduction cannot remove faults")
    if result.classification in ("reduced_and_1_minimal", "original_already_1_minimal"):
        if (
            result.best_schedule is None
            or len(result.deletion_checks) != result.final_fault_count
            or any(c.result.status != "not_reproduced" for c in result.deletion_checks)
        ):
            raise ValueError("1-minimality lacks conclusive deletion checks")
        expected_deletions = {
            subset_signature(
                type(result.best_schedule)(
                    faults=[
                        f
                        for f in result.best_schedule.faults
                        if f.fault_id != removed.fault_id
                    ]
                )
            )
            if result.final_fault_count > 1
            else "[]"
            for removed in result.best_schedule.faults
        }
        if {c.result.signature for c in result.deletion_checks} != expected_deletions:
            raise ValueError("1-minimality deletion checks do not match schedule")
    return result


def load_reduction(path: str | Path) -> ReductionResult:
    return _check_reduction(
        ReductionResult.model_validate_json(Path(path).read_text(encoding="utf-8"))
    )


def _validate_search_settings(experiment, record):
    if not record.result or "config" not in record.result:
        return
    search = (
        GeneticResult if record.method == "genetic" else SearchResult
    ).model_validate(record.result)
    cfg = search.config
    protocol = experiment.config
    if (
        search.method
        != ("seeded_genetic" if record.method == "genetic" else "seeded_random")
        or search.case_id != record.case_id
        or search.fixture_version != protocol.fixture_versions[record.case_id]
        or search.seed != record.seed
        or cfg.seed != record.seed
        or search.model_identity != protocol.model_identity
        or cfg.execution_limits != protocol.execution_limits
        or cfg.max_candidate_evaluations != protocol.candidate_budget
        or cfg.min_faults != protocol.candidate_min_faults
        or cfg.max_faults != protocol.candidate_max_faults
        or cfg.max_generation_attempts != protocol.candidate_generation_attempts
    ):
        raise ValueError("search settings do not match frozen experiment")
    if isinstance(search, GeneticResult) and (
        cfg.population_size != protocol.genetic_population
        or cfg.selected_parent_count != protocol.genetic_parent_count
        or cfg.generations != protocol.genetic_generations
        or cfg.offspring_generation_attempt_limit != protocol.genetic_offspring_attempts
    ):
        raise ValueError("genetic settings do not match frozen experiment")
    source = next(
        (
            s.runs[0].trace
            for s in experiment.screening
            if s.case_id == record.case_id and s.eligible and s.runs
        ),
        None,
    )
    if (
        source is not None
        and source.outcome
        and cfg.total_model_request_budget
        != source.outcome.model_calls + protocol.method_request_ceiling
    ):
        raise ValueError("search request ceiling does not match frozen experiment")


def _observations(experiment: ExperimentResult) -> list[Observation]:
    seen_ids = set()
    seen_searches = set()
    observations = []
    for record in experiment.searches:
        key = (record.case_id, record.seed, record.method)
        if (
            key in seen_searches
            or record.case_id not in experiment.config.case_ids
            or record.seed not in experiment.config.seeds
            or record.method not in experiment.config.methods
        ):
            raise ValueError("duplicate or incompatible search")
        seen_searches.add(key)
        _validate_search_settings(experiment, record)
        values = record.result.get("candidates", []) if record.result else []
        if record.candidate_evaluations != len(values):
            raise ValueError("candidate evaluation count mismatch")
        if record.confirmation is not None:
            _check_confirmation(record.confirmation)
            statuses = {
                "reproduced": "confirmed_flip",
                "not_reproduced": "not_reproduced",
                "inconclusive": "inconclusive",
            }
            if record.confirmation_status != statuses[record.confirmation.status.value]:
                raise ValueError("confirmation status does not match evidence")
            if (
                record.selected_index is None
                or not 1 <= record.selected_index <= len(values)
                or record.confirmation.model_identity
                != experiment.config.model_identity
                or record.confirmation.case_id != record.case_id
                or record.confirmation.fixture_version
                != experiment.config.fixture_versions[record.case_id]
                or record.confirmation.execution_limits
                != experiment.config.execution_limits
                or record.confirmation.confirmation_pairs
                != experiment.config.confirmation_pairs
            ):
                raise ValueError("confirmation selection or model identity mismatch")
            selected = values[record.selected_index - 1]
            selected = selected["candidate"] if record.method == "genetic" else selected
            if (
                selected["signature"] != record.selected_signature
                or record.confirmation.signature != record.selected_signature
            ):
                raise ValueError("confirmation does not match selected candidate")
        elif record.confirmation_status == "confirmed_flip":
            raise ValueError("confirmed status has no confirmation record")
        signatures = set()
        for index, entry in enumerate(values, 1):
            candidate = CandidateResult.model_validate(
                entry["candidate"] if record.method == "genetic" else entry
            )
            _check_candidate(
                candidate,
                record.case_id,
                experiment.config.fixture_versions[record.case_id],
            )
            if candidate.signature in signatures:
                raise ValueError("duplicate candidate signature in search")
            signatures.add(candidate.signature)
            if candidate.comparison:
                model = candidate.comparison.execution_metadata.get("model_identity")
                if model is not None and model != experiment.config.model_identity:
                    raise ValueError("candidate model identity differs from experiment")
                screening = next(
                    (
                        s
                        for s in experiment.screening
                        if s.case_id == record.case_id and s.eligible
                    ),
                    None,
                )
                if (
                    screening
                    and candidate.comparison.parent_run_id != screening.source_run_id
                ):
                    raise ValueError(
                        "candidate does not share the recorded screening source"
                    )
                for run in (
                    candidate.comparison.clean_run_id,
                    candidate.comparison.faulted_run_id,
                ):
                    if run in seen_ids:
                        raise ValueError("duplicate candidate trial identity")
                    seen_ids.add(run)
            observations.append(
                Observation(
                    id=f"{experiment.config.experiment_id}:{record.case_id}:{record.seed}:{record.method}:{index}",
                    case_id=record.case_id,
                    seed=record.seed,
                    method=record.method,
                    index=index,
                    candidate=candidate,
                    confirmation=record.confirmation_status
                    if record.selected_index == index
                    else None,
                )
            )
        if (
            record.initial_signatures
            and record.initial_signatures
            != [
                o.candidate.signature
                for o in observations
                if o.case_id == record.case_id
                and o.seed == record.seed
                and o.method == record.method
            ][:4]
        ):
            raise ValueError(
                "recorded initial signatures do not match candidate trials"
            )
    for case_id in experiment.config.case_ids:
        for seed in experiment.config.seeds:
            pair = [
                r
                for r in experiment.searches
                if r.case_id == case_id and r.seed == seed
            ]
            if len(pair) == 2 and any(r.initial_parity is True for r in pair):
                required = min(4, experiment.config.candidate_budget)
                if (
                    not all(
                        r.initial_parity is True
                        and len(r.initial_signatures) >= required
                        for r in pair
                    )
                    or pair[0].initial_signatures[:required]
                    != pair[1].initial_signatures[:required]
                ):
                    raise ValueError(
                        "claimed initial population parity is inconsistent"
                    )
    return observations


def load_experiment_artifacts(directory: str | Path) -> ExperimentResult:
    root = Path(directory)
    result = load_experiment(root / "result.json")
    config_path = root / "config.json"
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != result.protocol_sha256:
        raise ValueError("experiment protocol digest mismatch")
    if result.config != result.config.model_validate_json(
        config_path.read_text(encoding="utf-8")
    ):
        raise ValueError("experiment configuration mismatch")
    cases, evaluations = _fixtures()
    for case_id in result.config.case_ids:
        if (
            case_id not in cases
            or _fingerprint(cases[case_id])
            != result.config.fixture_fingerprints[case_id]
            or cases[case_id].fixture_version != result.config.fixture_versions[case_id]
        ):
            raise ValueError("experiment fixture fingerprint mismatch")
    seen = set()
    run_ids = set()
    for item in result.screening:
        if item.case_id not in result.config.case_ids or item.case_id in seen:
            raise ValueError("duplicate or unrelated screening case")
        seen.add(item.case_id)
        for run in item.runs:
            if run.trace.run_id in run_ids:
                raise ValueError("duplicate screening run identity")
            run_ids.add(run.trace.run_id)
            if verify_trace(run.trace, evaluations[item.case_id]) != run.verification:
                raise ValueError("screening verification mismatch")
    keys = set()
    for item in result.searches:
        key = (item.case_id, item.seed, item.method)
        if (
            key in keys
            or item.case_id not in result.config.case_ids
            or item.seed not in result.config.seeds
            or item.method not in result.config.methods
        ):
            raise ValueError("duplicate or incompatible search")
        keys.add(key)
        _validate_search_settings(result, item)
        if item.confirmation is not None:
            _check_confirmation(item.confirmation)
            if (
                item.confirmation.case_id != item.case_id
                or item.confirmation.model_identity != result.config.model_identity
                or item.confirmation.confirmation_pairs
                != result.config.confirmation_pairs
                or item.confirmation.execution_limits != result.config.execution_limits
            ):
                raise ValueError("incompatible confirmation")
            if (
                item.confirmation_status == "confirmed_flip"
                and item.confirmation.status != "reproduced"
            ):
                raise ValueError("confirmed status contradicts confirmation")
            values = item.result.get("candidates", []) if item.result else []
            if item.selected_index is None or not 1 <= item.selected_index <= len(
                values
            ):
                raise ValueError("confirmation has no selected candidate")
            selected = values[item.selected_index - 1]
            selected = selected["candidate"] if item.method == "genetic" else selected
            if (
                selected["signature"] != item.selected_signature
                or item.confirmation.signature != item.selected_signature
                or item.confirmation.schedule is None
                or item.confirmation.schedule.model_dump(mode="json")
                != selected["schedule"]
            ):
                raise ValueError("confirmation does not match selected schedule")
            for trial in item.confirmation.trials:
                for trace in (trial.source, trial.clean, trial.faulted):
                    if trace is not None:
                        if trace.run_id in run_ids:
                            raise ValueError("duplicate experiment run identity")
                        run_ids.add(trace.run_id)
        elif item.confirmation_status == "confirmed_flip":
            raise ValueError("confirmed status has no confirmation record")
    observations = _observations(result)
    for item in observations:
        if item.candidate.comparison:
            for run_id in (
                item.candidate.comparison.clean_run_id,
                item.candidate.comparison.faulted_run_id,
            ):
                if run_id in run_ids:
                    raise ValueError("duplicate experiment run identity")
                run_ids.add(run_id)
    if result.evidence and result.evidence.get("path"):
        path = Path(result.evidence["path"])
        if (
            path.is_absolute()
            or ".." in path.parts
            or not (root / path).is_file()
            or not (root / path).resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("invalid or missing evidence reference")
        load_bundle(root / path)
    return result


def _valid(candidate: CandidateResult) -> bool:
    comp = candidate.comparison
    return bool(
        comp
        and comp.execution_validity == "valid"
        and comp.clean_verification.classification == "correct"
        and comp.applied_fault_count == len(candidate.schedule.faults)
        and not comp.failed_faults
        and comp.faulted_verification.classification
        in ("correct", "incorrect", "review")
    )


def _capabilities(experiment: ExperimentResult) -> set[tuple[str, str]]:
    from faults import load_policy_context
    from search.random_search import _fields

    cases, _ = _fixtures()
    supported = set()
    for case_id in experiment.config.case_ids:
        case = cases[case_id]
        path = (
            Path(__file__).resolve().parents[2]
            / "fixtures"
            / "policy_order"
            / "shared"
            / f"{case.fixture_version}.json"
        )
        versions = load_policy_context(case, path).versions_oldest_first
        inputs = case.synthetic_inputs
        results = {
            "read_application": [inputs.get("application")],
            "get_policy_index": [inputs.get("policy_index")],
            "get_policy_version": list(inputs.get("policies", {}).values()),
        }
        for tool, payloads in results.items():
            for payload in payloads:
                for _, value, member in _fields(payload):
                    if member:
                        supported.add((tool, "missing_field"))
                    if type(value) in (bool, int, float, str):
                        supported.add((tool, "value_corruption"))
                    if (
                        isinstance(value, str)
                        and value in versions
                        and versions.index(value) > 0
                    ):
                        supported.add((tool, "stale_lookup"))
                    if isinstance(value, list) and len(value) > 1:
                        supported.add((tool, "reordered_search"))
    return supported


def build_fragility_matrix(experiment: ExperimentResult) -> list[MatrixCell]:
    observations = _observations(experiment)
    supported = _capabilities(experiment)
    cells = {
        (tool, op): MatrixCell(
            tool=tool,
            operation=op,
            status="untested" if (tool, op) in supported else "unsupported",
        )
        for tool in TOOLS
        for op in OPERATIONS
    }
    for item in observations:
        candidate = item.candidate
        if len(candidate.schedule.faults) != 1:
            continue
        fault = candidate.schedule.faults[0]
        cell = cells[(fault.target_tool, fault.operation.value)]
        cell.attempted += 1
        cell.trial_ids.append(item.id)
        comp = candidate.comparison
        if comp and comp.applied_fault_count == 1:
            cell.applied += 1
        if _valid(candidate):
            cell.valid += 1
            label = comp.faulted_verification.classification
            if label == "incorrect":
                cell.wrong += 1
            elif label == "correct":
                cell.correct += 1
            else:
                cell.review += 1
        elif candidate.error_type or (
            comp
            and (
                comp.execution_validity == "technical_failure"
                or comp.decision_comparison == "technical_failure"
            )
        ):
            cell.technical_failures += 1
        else:
            cell.invalid_or_incomplete += 1
    for cell in cells.values():
        if cell.valid:
            cell.status = "available"
            cell.error_rate = cell.wrong / cell.valid
        elif cell.attempted:
            cell.status = "attempted_invalid"
    return list(cells.values())


def search_comparison(experiment: ExperimentResult) -> dict[str, JsonValue]:
    observations = _observations(experiment)
    methods = {}
    for method in ("random", "genetic"):
        records = [r for r in experiment.searches if r.method == method]
        trials = [o for o in observations if o.method == method]
        flips = sum(
            o.candidate.classification == "candidate_decision_flip"
            and _valid(o.candidate)
            for o in trials
        )
        confirmed = sum(
            r.confirmation_status == "confirmed_flip"
            and r.confirmation is not None
            and r.confirmation.status == "reproduced"
            for r in records
        )
        tested = sum(r.candidate_evaluations > 0 for r in records)
        methods[method] = {
            "candidate_evaluations": len(trials),
            "unique_schedules": len({o.candidate.signature for o in trials}),
            "candidate_flips": flips,
            "candidate_flip_denominator": len(trials),
            "candidate_flip_rate": flips / len(trials) if trials else None,
            "confirmed_pairs": confirmed,
            "tested_pairs": tested,
            "confirmed_rate": confirmed / tested if tested else None,
            "completed_protocols": sum(r.status == "completed" for r in records),
            "incomplete_protocols": sum(
                r.status not in ("completed", "excluded") for r in records
            ),
            "search_model_requests": sum(r.method_model_requests for r in records),
            "confirmation_model_requests": sum(
                r.confirmation_model_requests for r in records
            ),
            "search_known_token_usage": dict(
                sum((Counter(r.method_token_usage) for r in records), Counter())
            ),
            "confirmation_known_token_usage": dict(
                sum((Counter(r.confirmation_token_usage) for r in records), Counter())
            ),
            "search_missing_usage_requests": sum(
                r.method_missing_usage_requests for r in records
            ),
            "confirmation_missing_usage_requests": sum(
                r.confirmation_missing_usage_requests for r in records
            ),
        }
    matched = Counter()
    pair_details = []
    for case_id in experiment.config.case_ids:
        for seed in experiment.config.seeds:
            pair = {
                r.method: r
                for r in experiment.searches
                if r.case_id == case_id and r.seed == seed
            }
            eligible = len(pair) == 2 and all(
                r.status == "completed"
                and r.initial_parity is True
                and r.confirmation_status
                in ("confirmed_flip", "not_reproduced", "no_candidate")
                for r in pair.values()
            )
            if not eligible:
                label = "incomplete_or_unavailable"
            else:
                random = pair["random"].confirmation_status == "confirmed_flip"
                genetic = pair["genetic"].confirmation_status == "confirmed_flip"
                label = (
                    "both"
                    if random and genetic
                    else "random_only"
                    if random
                    else "genetic_only"
                    if genetic
                    else "neither"
                )
            matched[label] += 1
            pair_details.append(
                {"case_id": case_id, "seed": seed, "classification": label}
            )
    denominator = sum(
        matched[key] for key in ("both", "random_only", "genetic_only", "neither")
    )
    return {
        "methods": methods,
        "matched_counts": {
            key: matched[key]
            for key in (
                "both",
                "genetic_only",
                "random_only",
                "neither",
                "incomplete_or_unavailable",
            )
        },
        "matched_denominator": denominator,
        "matched_pairs": pair_details,
        "matched_random_confirmed": matched["both"] + matched["random_only"],
        "matched_genetic_confirmed": matched["both"] + matched["genetic_only"],
    }


def summarize_reduction(result: ReductionResult) -> dict[str, JsonValue]:
    source = result.provenance.get("execution_source")
    if source is not None and source not in ("scripted", "live"):
        raise ValueError("invalid reduction execution source")
    if source is None:
        source = "unavailable"
    return {
        "case_id": result.original_confirmation.case_id,
        "fixture_version": result.original_confirmation.fixture_version,
        "model_identity": result.original_confirmation.model_identity,
        "execution_source": source,
        "execution_settings": result.original_confirmation.execution_limits.model_dump(
            mode="json"
        )
        if result.original_confirmation.execution_limits
        else None,
        "split": "development"
        if result.original_confirmation.case_id in ("S01", "S02")
        else "heldout",
        "original_fault_count": result.original_fault_count,
        "final_confirmed_fault_count": result.final_fault_count
        if result.best_schedule
        else None,
        "original_schedule": result.original_schedule.model_dump(mode="json"),
        "best_schedule": result.best_schedule.model_dump(mode="json")
        if result.best_schedule
        else None,
        "removed_faults": [f.model_dump(mode="json") for f in result.removed_faults],
        "reduction_percentage": result.reduction_ratio * 100
        if result.best_schedule
        else None,
        "classification": result.classification.value,
        "confirmation_pairs": result.config.confirmation_pairs,
        "accounting": result.accounting,
        "timeline": [
            {
                "kind": a.kind,
                "signature": a.result.signature,
                "status": a.result.status.value,
                "cached": a.cached,
                "trial_count": len(a.result.trials),
                "trial_runs": [
                    {
                        "source": t.source.run_id if t.source else None,
                        "clean": t.clean.run_id if t.clean else None,
                        "faulted": t.faulted.run_id if t.faulted else None,
                    }
                    for t in a.result.trials
                ],
            }
            for a in result.attempts
        ],
        "inconclusive_deletions": sum(
            a.result.status == "inconclusive" for a in result.deletion_checks
        ),
    }


def summarize_mitigation(result: MitigationResult) -> dict[str, JsonValue]:
    comparable = {
        "corrected_decision",
        "review_referral",
        "persistent_wrong_decision",
        "no_wrong_decision_before",
    }
    classifications = result.paired_classifications
    indexes = [i for i, label in enumerate(classifications) if label in comparable]
    before = sum(
        result.unguarded.trials[i].faulted_verification.classification == "incorrect"
        for i in indexes
    )
    after = sum(
        result.guarded.trials[i].faulted_verification.classification == "incorrect"
        for i in indexes
    )
    guarded_traces = [t.faulted for t in result.guarded.trials if t.faulted]
    guarded_clean = [t.clean for t in result.guarded.trials if t.clean]
    all_guarded = guarded_clean + guarded_traces
    actions = Counter(
        event.get("event")
        for trace in guarded_traces
        for event in trace.metadata.get("guard", {}).get("events", [])
    )
    before_latency = [
        result.unguarded.trials[i].faulted.outcome.latency_ms
        for i in indexes
        if result.unguarded.trials[i].faulted
        and result.unguarded.trials[i].faulted.outcome
    ]
    after_latency = [
        result.guarded.trials[i].faulted.outcome.latency_ms
        for i in indexes
        if result.guarded.trials[i].faulted and result.guarded.trials[i].faulted.outcome
    ]
    return {
        "case_id": result.case.case_id,
        "fixture_version": result.case.fixture_version,
        "fixture_fingerprint": result.fixture_fingerprint,
        "model_identity": result.model_identity,
        "execution_settings": result.execution_limits.model_dump(mode="json"),
        "execution_source": result.execution_source,
        "split": "development" if result.case.case_id in ("S01", "S02") else "heldout",
        "schedule": result.schedule.model_dump(mode="json"),
        "guard_config": result.safeguard.model_dump(mode="json"),
        "counts": result.counts,
        "paired_classifications": classifications,
        "trial_runs": [
            {
                "index": i + 1,
                "classification": label,
                "unguarded_source": result.unguarded.trials[i].source.run_id
                if i < len(result.unguarded.trials)
                and result.unguarded.trials[i].source
                else None,
                "unguarded_clean": result.unguarded.trials[i].clean.run_id
                if i < len(result.unguarded.trials) and result.unguarded.trials[i].clean
                else None,
                "unguarded_faulted": result.unguarded.trials[i].faulted.run_id
                if i < len(result.unguarded.trials)
                and result.unguarded.trials[i].faulted
                else None,
                "guarded_source": result.guarded.trials[i].source.run_id
                if i < len(result.guarded.trials) and result.guarded.trials[i].source
                else None,
                "guarded_clean": result.guarded.trials[i].clean.run_id
                if i < len(result.guarded.trials) and result.guarded.trials[i].clean
                else None,
                "guarded_faulted": result.guarded.trials[i].faulted.run_id
                if i < len(result.guarded.trials) and result.guarded.trials[i].faulted
                else None,
                "guard_events": result.guarded.trials[i]
                .faulted.metadata.get("guard", {})
                .get("events", [])
                if i < len(result.guarded.trials) and result.guarded.trials[i].faulted
                else [],
            }
            for i, label in enumerate(classifications)
        ],
        "comparable_pairs": len(indexes),
        "wrong_before": before,
        "wrong_after": after,
        "wrong_reduction": before - after,
        "before_wrong_rate": before / len(indexes) if indexes else None,
        "after_wrong_rate": after / len(indexes) if indexes else None,
        "recovery_attempts": actions["recovery_attempted"],
        "successful_recoveries": sum(
            bool(t.outcome and t.outcome.guard_action == "recovery_succeeded")
            for t in guarded_traces
        ),
        "guard_additional_model_calls": sum(
            t.metadata.get("guard", {}).get("additional_model_calls", 0)
            for t in all_guarded
        ),
        "guard_additional_tool_calls": sum(
            t.metadata.get("guard", {}).get("additional_tool_calls", 0)
            for t in all_guarded
        ),
        "guard_clean_additional_tool_calls": sum(
            t.metadata.get("guard", {}).get("additional_tool_calls", 0)
            for t in guarded_clean
        ),
        "guard_faulted_additional_tool_calls": sum(
            t.metadata.get("guard", {}).get("additional_tool_calls", 0)
            for t in guarded_traces
        ),
        "guard_additional_known_token_usage": dict(
            sum(
                (
                    Counter(
                        t.metadata.get("guard", {}).get(
                            "additional_known_token_usage", {}
                        )
                    )
                    for t in all_guarded
                ),
                Counter(),
            )
        ),
        "guard_additional_missing_usage_requests": sum(
            t.metadata.get("guard", {}).get("additional_missing_usage_requests", 0)
            for t in all_guarded
        ),
        "mean_faulted_latency_delta_ms": (
            sum(after_latency) / len(after_latency)
            - sum(before_latency) / len(before_latency)
        )
        if indexes
        and len(before_latency) == len(indexes)
        and len(after_latency) == len(indexes)
        and all(x is not None for x in before_latency + after_latency)
        else None,
        "accounting": result.accounting,
        "termination": result.termination,
        "limitations": [
            "Policy-version consistency cannot detect arbitrary income or policy-value corruption, or consistently corrupted observations.",
            "Fresh trials are independent; paired ordinal results do not prove causality.",
        ],
    }


def build_report(
    experiment: ExperimentResult,
    *,
    reductions: list[ReductionResult] | None = None,
    mitigations: list[MitigationResult] | None = None,
    bundles: list[EvidenceBundle] | None = None,
    replays: list[ReplayResult] | None = None,
    references: dict[str, str | None] | None = None,
) -> AnalyticsResult:
    cases, _ = _fixtures()
    for case_id in experiment.config.case_ids:
        if (
            case_id not in cases
            or _fingerprint(cases[case_id])
            != experiment.config.fixture_fingerprints[case_id]
        ):
            raise ValueError("experiment fixture fingerprint mismatch")
    observations = _observations(experiment)
    refs = references or {}
    for value in refs.values():
        if value is not None and not _safe_reference(value):
            raise ValueError("artifact references must be safe relative paths")
    warnings = [
        "Experiment, search, confirmation and reduction records have no explicit schema version; validated against current contracts."
    ]
    if (
        refs.get("experiment") is None
        or any(
            refs.get(f"reduction:{i}") is None for i, _ in enumerate(reductions or [])
        )
        or any(
            refs.get(f"mitigation:{i}") is None for i, _ in enumerate(mitigations or [])
        )
    ):
        warnings.append(
            "Some aggregates cannot be independently revalidated without their underlying artifact references."
        )
    if experiment.config.source_provenance is None:
        warnings.append(
            "Historical experiment has no captured source-file, loaded-function, lockfile or Python fingerprints."
        )
    if experiment.status != "completed":
        warnings.append("Experiment is partial; incomplete searches remain visible.")
    if experiment.config.sampling_settings is None:
        warnings.append("Provider sampling settings were not recorded.")
    if replays:
        warnings.append(
            "Fresh replay records do not identify their execution source; historical source is listed separately."
        )
    if any(
        r.result is not None and "config" not in r.result for r in experiment.searches
    ):
        warnings.append(
            "Some partial search records do not contain complete search settings."
        )
    if any(
        summarize_reduction(item)["execution_source"] == "unavailable"
        for item in (reductions or [])
    ):
        warnings.append(
            "Reduction records do not consistently identify execution source; they are kept separate."
        )
    matrix = build_fragility_matrix(experiment)
    impact = Counter()
    timeline = []
    multi = []
    search_by_key = {(r.case_id, r.seed, r.method): r for r in experiment.searches}
    for item in observations:
        candidate = item.candidate
        comparison = candidate.comparison
        record = search_by_key[(item.case_id, item.seed, item.method)]
        confirmation_trials = (
            record.confirmation.trials
            if item.confirmation and record.confirmation
            else []
        )
        if _valid(candidate):
            fault = comparison.faulted_verification
            label = fault.classification
            if label == "review":
                impact["review"] += 1
            elif label == "incorrect":
                impact[
                    "false_approval"
                    if fault.observed_decision == "approve"
                    else "false_rejection"
                ] += 1
            else:
                impact[
                    "correct_approval"
                    if fault.observed_decision == "approve"
                    else "correct_rejection"
                ] += 1
            impact["valid_comparisons"] += 1
            impact[f"citation_{fault.citation_classification.value}"] += 1
        elif candidate.error_type or (
            comparison and comparison.execution_validity == "technical_failure"
        ):
            impact["technical_failure"] += 1
        elif comparison and comparison.execution_validity in (
            "invalid_schedule",
            "valid",
        ):
            impact["invalid"] += 1
        else:
            impact["incomplete"] += 1
        timeline.append(
            {
                "trial_id": item.id,
                "case_id": item.case_id,
                "seed": item.seed,
                "method": item.method,
                "candidate_index": item.index,
                "signature": candidate.signature,
                "fault_count": len(candidate.schedule.faults),
                "classification": candidate.classification,
                "clean_run_id": comparison.clean_run_id if comparison else None,
                "faulted_run_id": comparison.faulted_run_id if comparison else None,
                "clean_verification": comparison.clean_verification.model_dump(
                    mode="json"
                )
                if comparison
                else None,
                "faulted_verification": comparison.faulted_verification.model_dump(
                    mode="json"
                )
                if comparison
                else None,
                "failed_faults": comparison.failed_faults if comparison else [],
                "confirmation": item.confirmation,
                "confirmation_trial_runs": [
                    {
                        "source": t.source.run_id if t.source else None,
                        "clean": t.clean.run_id if t.clean else None,
                        "faulted": t.faulted.run_id if t.faulted else None,
                    }
                    for t in confirmation_trials
                ],
            }
        )
        if len(candidate.schedule.faults) > 1:
            fault_ver = comparison.faulted_verification if comparison else None
            multi.append(
                {
                    "trial_id": item.id,
                    "case_id": item.case_id,
                    "method": item.method,
                    "seed": item.seed,
                    "signature": candidate.signature,
                    "schedule_size": len(candidate.schedule.faults),
                    "faults": [
                        f.model_dump(mode="json") for f in candidate.schedule.faults
                    ],
                    "candidate_evaluations": 1,
                    "valid_comparisons": int(_valid(candidate)),
                    "wrong": int(
                        bool(
                            _valid(candidate)
                            and fault_ver.classification == "incorrect"
                        )
                    ),
                    "correct": int(
                        bool(
                            _valid(candidate) and fault_ver.classification == "correct"
                        )
                    ),
                    "reviews": int(
                        bool(_valid(candidate) and fault_ver.classification == "review")
                    ),
                    "confirmed_failure": item.confirmation == "confirmed_flip",
                    "failed_and_unreached": comparison.failed_faults
                    if comparison
                    else [],
                }
            )
    comp = search_comparison(experiment)
    observations_count = len(observations)
    overview = {
        "experiment_id": experiment.config.experiment_id,
        "execution_source": experiment.config.execution_source,
        "evidence_kind": "fresh_experiment",
        "model_identity": experiment.config.model_identity,
        "selected_cases": list(experiment.config.case_ids),
        "eligible_cases": [s.case_id for s in experiment.screening if s.eligible],
        "excluded_cases": [
            {"case_id": s.case_id, "reasons": s.exclusions}
            for s in experiment.screening
            if not s.eligible
        ],
        "screening_unavailable": [
            c
            for c in experiment.config.case_ids
            if c not in {s.case_id for s in experiment.screening}
        ],
        "planned_searches": len(experiment.config.case_ids)
        * len(experiment.config.seeds)
        * len(experiment.config.methods),
        "completed_searches": sum(r.status == "completed" for r in experiment.searches),
        "incomplete_searches": sum(
            r.status not in ("completed", "excluded") for r in experiment.searches
        ),
        "candidate_evaluations": observations_count,
        "valid_comparisons": impact["valid_comparisons"],
        "invalid_or_incomplete": impact["invalid"] + impact["incomplete"],
        "technical_failures": impact["technical_failure"],
        "review_outcomes": impact["review"],
        "candidate_flips": sum(
            o.candidate.classification == "candidate_decision_flip"
            and _valid(o.candidate)
            for o in observations
        ),
        "confirmed_case_seed_method_pairs": sum(
            r.confirmation_status == "confirmed_flip"
            and r.confirmation is not None
            and r.confirmation.status == "reproduced"
            for r in experiment.searches
        ),
        "status": experiment.status,
        "source_provenance_status": (
            "compromised"
            if experiment.status == "provenance_compromised"
            else "captured"
            if experiment.config.source_provenance is not None
            else "unavailable"
        ),
        "repository_revision": experiment.config.repository_revision,
        "working_tree_dirty_at_capture": experiment.config.working_tree_dirty,
        "reference": refs.get("experiment"),
        "physical_model_requests": experiment.accounting.get("physical_model_requests"),
        "known_token_usage": experiment.accounting.get("known_token_usage"),
        "missing_usage_requests": experiment.accounting.get("missing_usage_requests"),
        "elapsed_ms": experiment.accounting.get("elapsed_ms"),
    }
    evidence = []
    seen_bundle = set()
    for index, bundle in enumerate(bundles or []):
        bundle = EvidenceBundle.model_validate_json(bundle.model_dump_json())
        payload = bundle.payload
        _check_fixture(payload.case, payload.evaluation)
        if payload.bundle_id in seen_bundle:
            raise ValueError("duplicate evidence bundle")
        seen_bundle.add(payload.bundle_id)
        recorded = playback(bundle)
        evidence.append(
            {
                "bundle_id": payload.bundle_id,
                "case_id": payload.case.case_id,
                "split": "development"
                if payload.case.case_id in ("S01", "S02")
                else "heldout",
                "execution_source": payload.execution_source,
                "evidence_kind": "recorded_playback",
                "model_identity": payload.source_state.model_identity,
                "fixture_version": payload.case.fixture_version,
                "fixture_fingerprint": payload.fixture_fingerprint,
                "execution_settings": payload.source_state.config,
                "reference": refs.get(f"bundle:{index}"),
                "playback": recorded.model_dump(mode="json"),
            }
        )
    for index, replay in enumerate(replays or []):
        matching = [
            bundle
            for bundle in (bundles or [])
            if bundle.payload.bundle_id == replay.bundle_id
        ]
        if (
            len(matching) != 1
            or compare_replay(
                matching[0],
                replay.clean_trace,
                replay.faulted_trace,
                replay.verification,
                selected_schedule=replay.selected_schedule,
            )
            != replay.comparison
        ):
            raise ValueError(
                "fresh replay is missing its matching bundle or is inconsistent"
            )
        if any(
            item.get("clean_run_id") == replay.clean_trace.run_id
            or item.get("faulted_run_id") == replay.faulted_trace.run_id
            for item in evidence
        ):
            raise ValueError("duplicate replay run identity")
        evidence.append(
            {
                "bundle_id": replay.bundle_id,
                "case_id": replay.clean_trace.case_id,
                "split": "development"
                if replay.clean_trace.case_id in ("S01", "S02")
                else "heldout",
                "fixture_version": matching[0].payload.case.fixture_version,
                "fixture_fingerprint": matching[0].payload.fixture_fingerprint,
                "execution_source": "unavailable",
                "recorded_execution_source": matching[0].payload.execution_source,
                "evidence_kind": "fresh_replay",
                "model_identity": matching[0].payload.source_state.model_identity,
                "clean_run_id": replay.clean_trace.run_id,
                "faulted_run_id": replay.faulted_trace.run_id,
                "reference": refs.get(f"replay:{index}"),
                "comparison": replay.comparison.model_dump(mode="json"),
                "new_model_requests": replay.new_model_requests,
                "new_known_token_usage": replay.new_known_token_usage,
                "new_missing_usage_requests": replay.new_missing_usage_requests,
            }
        )
    reductions_out = []
    reduction_runs = set()
    for index, result in enumerate(reductions or []):
        result = _check_reduction(result)
        for attempt in result.attempts:
            if attempt.cached:
                continue
            for trial in attempt.result.trials:
                for trace in (trial.source, trial.clean, trial.faulted):
                    if trace:
                        if trace.run_id in reduction_runs:
                            raise ValueError("duplicate reduction trial identity")
                        reduction_runs.add(trace.run_id)
        item = summarize_reduction(result)
        item["reference"] = refs.get(f"reduction:{index}")
        reductions_out.append(item)
    mitigations_out = []
    seen_runs = set()
    for index, result in enumerate(mitigations or []):
        result = _check_mitigation(result)
        for reproduction in (result.unguarded, result.guarded):
            _check_confirmation(reproduction)
            for trial in reproduction.trials:
                for trace in (trial.source, trial.clean, trial.faulted):
                    if trace:
                        if trace.run_id in seen_runs:
                            raise ValueError("duplicate mitigation run identity")
                        seen_runs.add(trace.run_id)
        item = summarize_mitigation(result)
        item["reference"] = refs.get(f"mitigation:{index}")
        mitigations_out.append(item)
    return AnalyticsResult(
        experiment_overview=overview,
        search_comparison=comp,
        fragility_matrix=matrix,
        multi_fault=multi,
        human_impact={
            **{
                key: impact[key]
                for key in (
                    "false_rejection",
                    "false_approval",
                    "correct_approval",
                    "correct_rejection",
                    "review",
                    "technical_failure",
                    "invalid",
                    "incomplete",
                    "valid_comparisons",
                    "citation_correct",
                    "citation_incorrect",
                    "citation_missing",
                )
            },
            "denominator": impact["valid_comparisons"],
            "trial_ids": [o.id for o in observations],
        },
        reductions=reductions_out,
        mitigations=mitigations_out,
        execution_accounting=experiment.accounting,
        evidence=evidence,
        trial_timeline=timeline,
        warnings=warnings,
        limitations=[
            "Discovery comparisons are not confirmation trials.",
            "Matrix error rates include valid reviews in the denominator.",
            "Synthetic outcomes are not measured impact on real applicants.",
            "1-minimal does not imply globally minimal.",
            "Recorded playback does not incur new model requests.",
            "Unsupported matrix cells mean no applicable values exist in the selected synthetic fixture schemas; operators are not globally restricted to a tool.",
            "Discovery comparisons are checked against stored verifier results; their historical branch traces are not independently reloaded from SQLite.",
        ],
    )


def save_analytics(result: AnalyticsResult, path: str | Path):
    checked = AnalyticsResult.model_validate_json(result.model_dump_json())
    data = checked.model_dump(mode="json")
    _check_sensitive(data)
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_analytics(path: str | Path) -> AnalyticsResult:
    path = Path(path)
    result = AnalyticsResult.model_validate_json(path.read_text(encoding="utf-8"))
    _check_sensitive(result.model_dump(mode="json"))
    root = path.resolve().parent
    for section in [
        result.experiment_overview,
        *result.reductions,
        *result.mitigations,
        *result.evidence,
    ]:
        ref = section.get("reference")
        if ref is not None and (
            not (root / ref).exists() or not (root / ref).resolve().is_relative_to(root)
        ):
            raise ValueError(
                "analytics artifact reference is missing or escapes output directory"
            )
    experiment_ref = result.experiment_overview.get("reference")
    if experiment_ref is not None:
        source = load_experiment_artifacts(root / experiment_ref)
        rebuilt = build_report(source)
        if source.config.source_provenance is None:
            warning = "Historical experiment has no captured source-file, loaded-function, lockfile or Python fingerprints."
            if warning not in result.warnings:
                result.warnings.append(warning)
        for key, value in result.experiment_overview.items():
            if (
                key != "reference"
                and key in rebuilt.experiment_overview
                and rebuilt.experiment_overview[key] != value
            ):
                raise ValueError(f"analytics overview {key} disagrees with experiment")
        for field in (
            "search_comparison",
            "fragility_matrix",
            "multi_fault",
            "human_impact",
            "execution_accounting",
            "trial_timeline",
        ):
            if getattr(result, field) != getattr(rebuilt, field):
                raise ValueError(f"analytics {field} disagrees with experiment")
    else:
        warning = "Some aggregates cannot be independently revalidated without their underlying artifact references."
        if warning not in result.warnings:
            result.warnings.append(warning)
    for sections, loader, summarize_section in (
        (result.reductions, load_reduction, summarize_reduction),
        (result.mitigations, load_mitigation, summarize_mitigation),
    ):
        for section in sections:
            ref = section.get("reference")
            if ref is None:
                warning = "Some aggregates cannot be independently revalidated without their underlying artifact references."
                if warning not in result.warnings:
                    result.warnings.append(warning)
                continue
            expected = summarize_section(loader(root / ref))
            if {k: v for k, v in section.items() if k != "reference"} != expected:
                raise ValueError(
                    "analytics evidence summary disagrees with source record"
                )
    bundles = {}
    for item in result.evidence:
        ref = item.get("reference")
        if item.get("evidence_kind") == "recorded_playback" and ref is not None:
            bundle = load_bundle(root / ref)
            payload = bundle.payload
            expected = {
                "bundle_id": payload.bundle_id,
                "case_id": payload.case.case_id,
                "split": "development"
                if payload.case.case_id in ("S01", "S02")
                else "heldout",
                "execution_source": payload.execution_source,
                "model_identity": payload.source_state.model_identity,
                "fixture_version": payload.case.fixture_version,
                "fixture_fingerprint": payload.fixture_fingerprint,
                "execution_settings": payload.source_state.config,
                "playback": playback(bundle).model_dump(mode="json"),
            }
            if any(item.get(key) != value for key, value in expected.items()):
                raise ValueError("analytics playback disagrees with evidence bundle")
            bundles[bundle.payload.bundle_id] = bundle
    for item in result.evidence:
        if (
            item.get("evidence_kind") == "fresh_replay"
            and item.get("reference") is not None
        ):
            if item.get("bundle_id") not in bundles:
                raise ValueError("fresh replay has no referenced bundle")
            replay = load_replay(root / item["reference"], bundles[item["bundle_id"]])
            bundle = bundles[item["bundle_id"]]
            if (
                item.get("comparison") != replay.comparison.model_dump(mode="json")
                or item.get("new_model_requests") != replay.new_model_requests
                or item.get("new_known_token_usage") != replay.new_known_token_usage
                or item.get("new_missing_usage_requests")
                != replay.new_missing_usage_requests
                or item.get("execution_source") != "unavailable"
                or item.get("recorded_execution_source")
                != bundle.payload.execution_source
                or item.get("model_identity")
                != bundle.payload.source_state.model_identity
                or item.get("clean_run_id") != replay.clean_trace.run_id
                or item.get("faulted_run_id") != replay.faulted_trace.run_id
                or item.get("case_id") != bundle.payload.case.case_id
                or item.get("fixture_version") != bundle.payload.case.fixture_version
                or item.get("fixture_fingerprint") != bundle.payload.fixture_fingerprint
            ):
                raise ValueError("analytics replay disagrees with source record")
    return result


def save_matrix_csv(result: AnalyticsResult, path: str | Path):
    result = AnalyticsResult.model_validate_json(result.model_dump_json())
    fields = [
        "tool",
        "operation",
        "status",
        "attempted",
        "applied",
        "valid",
        "wrong",
        "correct",
        "review",
        "invalid_or_incomplete",
        "technical_failures",
        "error_rate",
    ]
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            cell.model_dump(mode="json") for cell in result.fragility_matrix
        )
