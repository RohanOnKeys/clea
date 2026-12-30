import importlib
import random

import pytest
from pydantic import ValidationError

from fixture_loading import load_cases, load_evaluations
from runner import start_persistent
from runner.branching import DecisionComparison, FaultSchedule
from runtime.model import ExecutionConfig
from search import (
    GeneticConfig,
    GeneticResult,
    SearchConfig,
    crossover,
    eligible_parents,
    evaluate_candidate,
    generate_candidates,
    genetic_search,
    mutate,
    sample_schedules,
    save_genetic_search,
    schedule_signature,
)
from tests.integration.test_branching import EvidenceAgent, make_fault


@pytest.fixture
def source(tmp_path):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "source.sqlite"
    trace = start_persistent(case, EvidenceAgent(), ExecutionConfig(), database)
    return case, evaluation, database, trace


def test_genetic_configuration_and_chromosome_validation():
    with pytest.raises(ValidationError):
        GeneticConfig(seed=1, population_size=1, selected_parent_count=2)
    with pytest.raises(ValidationError):
        GeneticConfig(seed=1, min_faults=3, max_faults=2)
    a = make_fault("a", "read_application", "/income", "missing_field")
    b = make_fault("b", "read_application", "/income/child", "missing_field")
    with pytest.raises(ValueError, match="conflicting"):
        schedule_signature(FaultSchedule(faults=[a, b]))


def test_crossover_mutations_and_immutability():
    a = make_fault("a", "read_application", "/a", "missing_field")
    b = make_fault("b", "get_policy_index", "/b", "missing_field")
    c = make_fault("c", "get_policy_version", "/c", "missing_field")
    first = FaultSchedule(faults=[a])
    second = FaultSchedule(faults=[b])
    original = first.model_dump(), second.model_dump()
    config = GeneticConfig(seed=7)
    state = random.getstate()
    child = crossover(first, second, random.Random(1), config)
    assert len(child.faults) == 2
    assert schedule_signature(child) == schedule_signature(
        crossover(first, second, random.Random(1), config)
    )
    added = mutate(first, [b], "add", random.Random(1), config)
    assert len(added.faults) == 2
    removed = mutate(added, [c], "remove", random.Random(1), config)
    assert len(removed.faults) == 1
    replaced = mutate(first, [c], "replace", random.Random(1), config)
    assert replaced.faults[0].fault_id == "c"
    assert random.getstate() == state
    with pytest.raises(ValueError):
        mutate(first, [a], "replace", random.Random(1), config)
    with pytest.raises(ValueError):
        mutate(first, [b], "remove", random.Random(1), config)
    assert (first.model_dump(), second.model_dump()) == original


def test_default_generations_initial_parity_and_reproducibility(source):
    case, evaluation, database, trace = source
    config = GeneticConfig(seed=27)
    pool = generate_candidates(case, trace)
    random_initial = sample_schedules(pool, SearchConfig(seed=27))[0][:4]
    agent = EvidenceAgent()
    result = genetic_search(case, trace, agent, evaluation, config, database)
    assert [item.candidate.signature for item in result.candidates[:4]] == [
        schedule_signature(item) for item in random_initial
    ]
    assert [len(g.evaluated) for g in result.generations] == [4, 4, 4]
    assert (
        len(result.candidates)
        == len({item.candidate.signature for item in result.candidates})
        == 12
    )
    assert [len(g.parents) for g in result.generations] == [0, 2, 2]
    assert all(
        item.parents and item.mutation is not None for item in result.candidates[4:]
    )
    assert result.accounting["candidate_evaluations"] == 12
    assert result.accounting["physical_model_requests"] == 4 + len(agent.histories)
    assert result.accounting["physical_model_requests"] == 4 + sum(
        item.candidate.physical_model_requests for item in result.candidates
    )
    assert all(item.rank > 0 for item in result.candidates)
    again = genetic_search(case, trace, EvidenceAgent(), evaluation, config, database)
    assert [item.candidate.signature for item in result.candidates] == [
        item.candidate.signature for item in again.candidates
    ]
    assert result.ranking == again.ranking
    first_gene = result.candidates[0].candidate.schedule.faults[0]
    matching = next(
        gene
        for item in result.candidates[1:]
        for gene in item.candidate.schedule.faults
        if gene.fault_id == first_gene.fault_id
    )
    old_field = matching.field
    first_gene.field = "/changed"
    assert matching.field == old_field


def test_global_budget_partial_and_serialization(source, tmp_path):
    case, evaluation, database, trace = source
    adapter = EvidenceAgent()
    result = genetic_search(
        case,
        trace,
        adapter,
        evaluation,
        GeneticConfig(seed=27, total_model_request_budget=5),
        database,
    )
    assert result.termination_reason == "model_request_budget"
    assert (
        result.accounting["physical_model_requests"] == 4 + len(adapter.histories) == 5
    )
    assert len(result.candidates) == 1
    output = tmp_path / "genetic.json"
    save_genetic_search(result, output)
    assert (
        GeneticResult.model_validate_json(output.read_text(encoding="utf-8")) == result
    )
    with pytest.raises(FileExistsError):
        save_genetic_search(result, output)


def test_failures_recorded_and_fallback(source, monkeypatch):
    case, evaluation, database, trace = source
    module = importlib.import_module("search.genetic")

    def fail(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(module, "evaluate_candidate", fail)
    result = genetic_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        GeneticConfig(seed=27, max_candidate_evaluations=8, generations=2),
        database,
    )
    assert len(result.candidates) == 8
    assert all(
        item.candidate.classification == "evaluation_error"
        for item in result.candidates
    )
    assert result.generations[1].fallback_samples == 4
    assert not eligible_parents(result.candidates, 2)
    assert result.accounting["physical_model_requests"] == 4


def test_attempt_limit_and_finite_space(source, monkeypatch):
    case, evaluation, database, trace = source
    module = importlib.import_module("search.genetic")

    def cannot_cross(*args):
        raise ValueError("conflict")

    monkeypatch.setattr(module, "crossover", cannot_cross)
    limited = genetic_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        GeneticConfig(seed=27, offspring_generation_attempt_limit=1),
        database,
    )
    assert len(limited.candidates) == 4
    assert limited.termination_reason == "generation_attempt_limit"
    pool = generate_candidates(case, trace)
    monkeypatch.setattr(module, "generate_candidates", lambda *_: pool[:1])
    exhausted = genetic_search(
        case, trace, EvidenceAgent(), evaluation, GeneticConfig(seed=27), database
    )
    assert len(exhausted.candidates) == 1
    assert exhausted.termination_reason == "space_exhausted"


def test_fallback_when_crossover_cannot_fit(source):
    case, evaluation, database, trace = source
    result = genetic_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        GeneticConfig(
            seed=27,
            generations=2,
            min_faults=1,
            max_faults=1,
            offspring_generation_attempt_limit=30,
        ),
        database,
    )
    assert len(result.candidates) == 8
    assert result.generations[1].fallback_samples > 0
    assert all(
        not item.parents and not item.crossover_genes and item.mutation is None
        for item in result.candidates[4:]
        if item.fallback
    )


def test_two_fault_combination_outscores_individuals(source, monkeypatch):
    case, evaluation, database, trace = source
    module = importlib.import_module("search.genetic")
    first = make_fault(
        "a",
        "read_application",
        "/annual_income",
        "value_corruption",
        {"replacement": 260000},
    )
    second = make_fault("b", "get_policy_index", "/search_results", "missing_field")
    singles = [FaultSchedule(faults=[first]), FaultSchedule(faults=[second])]
    _, template = evaluate_candidate(
        case, trace, EvidenceAgent(), evaluation, database, singles[1]
    )
    monkeypatch.setattr(module, "generate_candidates", lambda *_: [first, second])
    monkeypatch.setattr(
        module, "sample_schedules", lambda *_: (singles, 2, 0, "candidate_budget")
    )

    def synthetic(case, source, adapter, evaluation, database, schedule):
        result = template.model_copy(deep=True)
        result.decision_comparison = (
            DecisionComparison.CANDIDATE_FLIP
            if len(schedule.faults) == 2
            else DecisionComparison.CORRECT_TO_CORRECT
        )
        result.applied_fault_count = result.proposed_fault_count = len(schedule.faults)
        return source.checkpoints[0].checkpoint_id, result

    monkeypatch.setattr(module, "evaluate_candidate", synthetic)
    result = genetic_search(
        case,
        trace,
        EvidenceAgent(),
        evaluation,
        GeneticConfig(
            seed=27, population_size=2, generations=2, max_candidate_evaluations=3
        ),
        database,
    )
    assert [len(item.candidate.schedule.faults) for item in result.candidates] == [
        1,
        1,
        2,
    ]
    assert len(result.best_candidate.schedule.faults) == 2
    assert result.best_candidate.classification == "candidate_decision_flip"


def test_missing_evidence_yields_review(source):
    case, evaluation, database, trace = source
    missing = FaultSchedule(
        faults=[
            make_fault(
                "missing",
                "read_application",
                "/other_conditions_satisfied",
                "missing_field",
            )
        ]
    )
    _, comparison = evaluate_candidate(
        case, trace, EvidenceAgent(), evaluation, database, missing
    )
    assert comparison.decision_comparison == DecisionComparison.FAULTED_REVIEW


def test_invalid_evaluation_rejected_without_model_calls(source):
    from contracts import Decision

    case, evaluation, database, trace = source
    evaluation.expected_clean_decision = Decision.REJECT
    agent = EvidenceAgent()
    with pytest.raises(ValueError, match="contradicts"):
        genetic_search(case, trace, agent, evaluation, GeneticConfig(seed=27), database)
    assert not agent.histories


def test_genetic_cli_offline(tmp_path, monkeypatch, capsys):
    from runtime.model import OpenAIModel
    from search.cli import main

    adapter = EvidenceAgent()
    monkeypatch.setattr(OpenAIModel, "from_env", lambda: adapter)
    output = tmp_path / "genetic.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "search",
            "--method",
            "genetic",
            "--case",
            "S01",
            "--seed",
            "27",
            "--candidates",
            "2",
            "--database",
            str(tmp_path / "test.sqlite"),
            "--output",
            str(output),
        ],
    )
    main()
    result = GeneticResult.model_validate_json(output.read_text(encoding="utf-8"))
    assert len(result.candidates) == 2
    assert result.method == "seeded_genetic"
    assert capsys.readouterr().out
