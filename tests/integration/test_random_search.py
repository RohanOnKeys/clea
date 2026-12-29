import importlib
import random

import pytest
from pydantic import ValidationError

from contracts import Decision
from faults import apply_fault, load_policy_context
from fixture_loading import load_cases, load_evaluations
from runner import start_persistent
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig
from search import (
    CandidateResult,
    SearchConfig,
    SearchResult,
    evaluate_candidate,
    generate_candidates,
    random_search,
    rank_candidates,
    sample_schedules,
    save_search,
    schedule_signature,
)
from tests.integration.test_branching import EvidenceAgent, make_fault


@pytest.fixture
def source(tmp_path):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "source.sqlite"
    limits = ExecutionConfig()
    trace = start_persistent(case, EvidenceAgent(), limits, database)
    return case, evaluation, database, limits, trace


def test_generate_all_operators_and_isolation(source):
    case, _, _, _, trace = source
    before_case, before_trace = case.model_dump(), trace.model_dump()
    candidates = generate_candidates(case, trace)
    assert {f.operation.value for f in candidates} == {
        "stale_lookup",
        "value_corruption",
        "missing_field",
        "reordered_search",
    }
    context = load_policy_context(case, "fixtures/policy_order/shared/1.json")
    for fault in candidates:
        checkpoint = next(
            c
            for c in trace.checkpoints
            if c.tool_name == fault.target_tool and c.call_number == fault.call_number
        )
        _, record = apply_fault(checkpoint, fault, policy_context=context)
        assert record.applied
    assert any(
        f.field == "/annual_income" and f.parameters.get("replacement") == 250001
        for f in candidates
    )
    assert case.model_dump() == before_case and trace.model_dump() == before_trace


def test_sampling_repeatability_conflicts_and_global_random_state(source):
    case, _, _, _, trace = source
    candidates = generate_candidates(case, trace)
    config = SearchConfig(seed=33, max_candidate_evaluations=12)
    state = random.getstate()
    first, _, _, _ = sample_schedules(candidates, config)
    second, _, _, _ = sample_schedules(candidates, config)
    alternate, _, _, _ = sample_schedules(
        candidates, SearchConfig(seed=34, max_candidate_evaluations=12)
    )
    assert random.getstate() == state
    assert [schedule_signature(s) for s in first] == [
        schedule_signature(s) for s in second
    ]
    assert [schedule_signature(s) for s in first] != [
        schedule_signature(s) for s in alternate
    ]
    assert len({schedule_signature(s) for s in first}) == 12
    assert all(1 <= len(s.faults) <= 3 for s in first)


def test_canonical_signatures_and_conflicts(source):
    case, _, _, _, trace = source
    candidates = generate_candidates(case, trace)
    one = next(f for f in candidates if f.target_tool == "read_application")
    other = next(f for f in candidates if f.target_tool == "get_policy_index")
    renamed = one.model_copy(update={"fault_id": "different", "seed": 123})
    assert schedule_signature(FaultSchedule(faults=[one, other])) == schedule_signature(
        FaultSchedule(faults=[other, renamed])
    )
    duplicate = one.model_copy(update={"fault_id": "other"})
    with pytest.raises(ValueError, match="conflicting"):
        schedule_signature(FaultSchedule(faults=[one, duplicate]))


def test_exhaustion_and_bounded_attempts(source):
    case, _, _, _, trace = source
    only = generate_candidates(case, trace)[0]
    schedules, attempts, _, reason = sample_schedules(
        [only], SearchConfig(seed=1, max_candidate_evaluations=12)
    )
    assert len(schedules) == attempts == 1 and reason == "space_exhausted"
    schedules, attempts, _, reason = sample_schedules(
        [only],
        SearchConfig(seed=1, max_candidate_evaluations=12, max_generation_attempts=1),
    )
    assert len(schedules) == 1 and attempts == 1
    assert reason in {"space_exhausted", "generation_attempt_limit"}
    with pytest.raises(ValidationError):
        SearchConfig(seed=1, min_faults=3, max_faults=1)


def test_bounded_conflict_rejections(source, monkeypatch):
    case, _, _, _, trace = source
    pool = generate_candidates(case, trace)
    first = next(
        f
        for f in pool
        if f.target_tool == "read_application" and f.field == "/annual_income"
    )
    second = next(
        f
        for f in pool
        if f.target_tool == "read_application"
        and f.field == "/annual_income"
        and f.fault_id != first.fault_id
    )
    module = importlib.import_module("search.random_search")
    monkeypatch.setattr(module.math, "comb", lambda *_: 100000)
    schedules, attempts, rejections, reason = sample_schedules(
        [first, second],
        SearchConfig(seed=1, min_faults=2, max_faults=2, max_generation_attempts=3),
    )
    assert not schedules and attempts == rejections == 3
    assert reason == "generation_attempt_limit"


def test_evaluation_budget_and_serialization(source, tmp_path):
    case, evaluation, database, limits, trace = source
    result = random_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        SearchConfig(seed=8, max_candidate_evaluations=4, execution_limits=limits),
        database,
    )
    assert result.accounting["candidate_evaluations"] == 4
    assert result.termination_reason == "candidate_budget"
    assert len(result.candidates) == len({c.signature for c in result.candidates}) == 4
    assert result.accounting["physical_model_requests"] == 4 + sum(
        c.physical_model_requests for c in result.candidates
    )
    path = tmp_path / "result.json"
    save_search(result, path)
    assert SearchResult.model_validate_json(path.read_text(encoding="utf-8")) == result
    with pytest.raises(FileExistsError):
        save_search(result, path)


def test_global_request_budget_counts_partial_execution(source):
    case, evaluation, database, limits, trace = source
    agent = EvidenceAgent()
    result = random_search(
        case,
        trace,
        agent,
        evaluation,
        SearchConfig(
            seed=12,
            max_candidate_evaluations=12,
            total_model_request_budget=5,
            execution_limits=limits,
        ),
        database,
    )
    assert result.termination_reason == "model_request_budget"
    assert result.accounting["physical_model_requests"] <= 5
    assert result.accounting["physical_model_requests"] == 4 + len(agent.histories)
    assert result.accounting["candidate_evaluations"] >= 1
    assert any(c.classification == "technical_failure" for c in result.candidates)


def test_failed_evaluations_count(source, monkeypatch):
    case, evaluation, database, limits, trace = source

    def fail(*args):
        raise RuntimeError("internal")

    monkeypatch.setattr(
        importlib.import_module("search.random_search"), "evaluate_candidate", fail
    )
    result = random_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        SearchConfig(seed=2, max_candidate_evaluations=3, execution_limits=limits),
        database,
    )
    assert len(result.candidates) == 3
    assert all(
        c.classification == "evaluation_error" and c.error_type == "RuntimeError"
        for c in result.candidates
    )
    assert result.accounting["physical_model_requests"] == 4


def test_technical_and_incorrect_clean(source):
    case, evaluation, database, limits, trace = source

    class Broken(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            raise RuntimeError("failure")

    result = random_search(
        case,
        trace,
        Broken(),
        evaluation,
        SearchConfig(seed=8, max_candidate_evaluations=2, execution_limits=limits),
        database,
    )
    assert all(c.classification == "technical_failure" for c in result.candidates)

    class Incorrect(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final is not None:
                response.final.decision = Decision.REJECT
            return response

    other_db = database.parent / "incorrect.sqlite"
    source_trace = start_persistent(case, Incorrect(), limits, other_db)
    incorrect = random_search(
        case,
        source_trace,
        Incorrect(),
        evaluation,
        SearchConfig(seed=8, max_candidate_evaluations=2, execution_limits=limits),
        other_db,
    )
    assert all(c.comparison is not None for c in incorrect.candidates)
    assert any(
        c.comparison.clean_verification.classification == "incorrect"
        for c in incorrect.candidates
    )
    reorder = FaultSchedule(
        faults=[
            make_fault(
                "order",
                "get_policy_index",
                "/search_results",
                "reordered_search",
                {"permutation": [1, 0]},
            )
        ]
    )
    _, comparison = evaluate_candidate(
        case, source_trace, Incorrect(), evaluation, other_db, reorder
    )
    assert comparison.decision_comparison == "incorrect_clean_baseline"


def test_candidate_generator_not_dependent_on_evaluation(source):
    case, evaluation, _, _, trace = source
    first = generate_candidates(case, trace)
    evaluation.expected_clean_decision = Decision.REJECT
    assert generate_candidates(case, trace) == first
    altered = trace.model_copy(deep=True)
    altered.case_id = "different"
    with pytest.raises(ValueError, match="fixture"):
        generate_candidates(case, altered)


def test_comparison_classifications_and_ranking(source):
    case, evaluation, database, _, trace = source
    income = make_fault(
        "income",
        "read_application",
        "/annual_income",
        "value_corruption",
        {"replacement": 260000},
    )
    reorder = make_fault(
        "order",
        "get_policy_index",
        "/search_results",
        "reordered_search",
        {"permutation": [1, 0]},
    )
    missing = make_fault(
        "missing", "get_policy_version", "/income_limit", "missing_field"
    )
    schedules = [
        FaultSchedule(faults=[income]),
        FaultSchedule(faults=[income, reorder]),
        FaultSchedule(faults=[reorder]),
        FaultSchedule(faults=[missing]),
    ]
    results = []
    for schedule in schedules:
        checkpoint, comparison = evaluate_candidate(
            case, trace, EvidenceAgent(), evaluation, database, schedule
        )
        results.append(
            CandidateResult(
                signature=schedule_signature(schedule),
                schedule=schedule,
                source_checkpoint_id=checkpoint,
                comparison=comparison,
                classification=comparison.decision_comparison.value,
            )
        )
    assert [item.classification for item in results] == [
        "candidate_decision_flip",
        "candidate_decision_flip",
        "correct_to_correct",
        "faulted_review",
    ]
    ranking = rank_candidates(list(reversed(results)))
    assert ranking == [item.signature for item in results]


def test_retries_cannot_cross_global_budget(source):
    from runtime.model import TransientModelError

    case, evaluation, database, limits, trace = source

    class Retrying(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            self.histories.append(messages)
            raise TransientModelError("offline retry")

    adapter = Retrying()
    result = random_search(
        case,
        trace,
        adapter,
        evaluation,
        SearchConfig(
            seed=1,
            max_candidate_evaluations=2,
            total_model_request_budget=5,
            execution_limits=limits,
        ),
        database,
    )
    assert len(adapter.histories) == 1
    assert result.accounting["physical_model_requests"] == 5
    assert result.accounting["continuation_missing_usage_requests"] == 1
    assert len(result.candidates) == 1


def test_cli_source_obeys_global_budget(tmp_path, monkeypatch, capsys):
    from runtime.model import OpenAIModel
    from search.cli import main

    agent = EvidenceAgent()
    monkeypatch.setattr(OpenAIModel, "from_env", lambda: agent)
    output = tmp_path / "result.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "random-search",
            "--case",
            "S01",
            "--seed",
            "3",
            "--model-budget",
            "1",
            "--database",
            str(tmp_path / "search.sqlite"),
            "--output",
            str(output),
        ],
    )
    main()
    result = SearchResult.model_validate_json(output.read_text(encoding="utf-8"))
    assert result.accounting["physical_model_requests"] == len(agent.histories) == 1
    assert result.termination_reason == "model_request_budget"
    assert not result.candidates
    assert capsys.readouterr().out
