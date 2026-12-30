import json

import pytest

from contracts import Decision
from fixture_loading import load_cases, load_evaluations
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig
from search.reduction import (
    ReductionConfig,
    ReductionResult,
    reduce_faults,
    save_reduction,
)
from search.reproduction import (
    ConfirmationConfig,
    ConfirmationEvaluator,
    ReproductionResult,
    ReproductionStatus,
    subset_signature,
)
from tests.integration.test_branching import EvidenceAgent, make_fault


def faults():
    return [
        make_fault(
            "A",
            "read_application",
            "/annual_income",
            "value_corruption",
            {"replacement": 260000},
        ),
        make_fault("B", "get_policy_index", "/search_results", "missing_field"),
        make_fault("C", "get_policy_version", "/income_limit", "missing_field"),
    ]


class Fake:
    def __init__(self, rule):
        self.rule = rule
        self.calls = []

    def confirm(self, schedule, target):
        ids = tuple(f.fault_id for f in schedule.faults) if schedule else ()
        self.calls.append(ids)
        status = self.rule(set(ids))
        return ReproductionResult(
            case_id="S01",
            fixture_version="1",
            schedule=schedule,
            signature=subset_signature(schedule),
            expected_decision=Decision.APPROVE,
            target_decision=target,
            status=status,
            reason="scripted",
            trials=[],
            accounting={
                "physical_model_requests": 0,
                "known_token_usage": {},
                "missing_usage_requests": 0,
            },
        )


def test_mandatory_interaction_and_cache():
    initial = FaultSchedule(faults=faults())
    original = initial.model_dump()
    evaluator = Fake(
        lambda ids: (
            ReproductionStatus.REPRODUCED
            if {"A", "B"} <= ids
            else ReproductionStatus.NOT_REPRODUCED
        )
    )
    result = reduce_faults(initial, Decision.REJECT, evaluator, ReductionConfig())
    assert [f.fault_id for f in result.best_schedule.faults] == ["A", "B"]
    assert [f.fault_id for f in result.removed_faults] == ["C"]
    assert result.classification == "reduced_and_1_minimal"
    assert all(
        check.result.status == ReproductionStatus.NOT_REPRODUCED
        for check in result.deletion_checks
    )
    assert any(
        attempt.kind == "complement"
        and attempt.result.status == ReproductionStatus.REPRODUCED
        for attempt in result.attempts
    )
    assert (
        len(evaluator.calls)
        == len(set(evaluator.calls))
        == result.accounting["subset_evaluations"]
    )
    assert initial.model_dump() == original


def test_single_empty_and_inconclusive_deletion():
    schedule = FaultSchedule(faults=faults()[:1])
    evaluator = Fake(
        lambda ids: (
            ReproductionStatus.REPRODUCED if ids else ReproductionStatus.NOT_REPRODUCED
        )
    )
    result = reduce_faults(schedule, Decision.REJECT, evaluator, ReductionConfig())
    assert result.classification == "original_already_1_minimal"
    assert result.deletion_checks[0].schedule is None
    uncertain = Fake(
        lambda ids: (
            ReproductionStatus.REPRODUCED if ids else ReproductionStatus.INCONCLUSIVE
        )
    )
    assert (
        reduce_faults(
            schedule, Decision.REJECT, uncertain, ReductionConfig()
        ).classification
        == "partially_reduced"
    )
    with pytest.raises(ValueError):
        ConfirmationConfig(confirmation_pairs=2)


@pytest.mark.parametrize(
    ("status", "classification"),
    [
        (ReproductionStatus.NOT_REPRODUCED, "original_failure_not_reproduced"),
        (ReproductionStatus.INCONCLUSIVE, "original_failure_inconclusive"),
    ],
)
def test_original_not_confirmed(status, classification):
    result = reduce_faults(
        FaultSchedule(faults=faults()),
        Decision.REJECT,
        Fake(lambda ids: status),
        ReductionConfig(),
    )
    assert result.classification == classification
    assert result.best_schedule is None


def test_subset_budget_preserves_confirmed_result():
    evaluator = Fake(
        lambda ids: (
            ReproductionStatus.REPRODUCED
            if {"A", "B"} <= ids
            else ReproductionStatus.NOT_REPRODUCED
        )
    )
    result = reduce_faults(
        FaultSchedule(faults=faults()),
        Decision.REJECT,
        evaluator,
        ReductionConfig(max_subset_evaluations=2),
    )
    assert result.classification == "budget_exhausted"
    assert len(result.best_schedule.faults) == 3
    assert result.accounting["subset_evaluations"] == 2


def test_partial_reduction_does_not_claim_minimality():
    def rule(ids):
        if {"A", "B"} <= ids:
            return ReproductionStatus.REPRODUCED
        if ids == {"A"}:
            return ReproductionStatus.INCONCLUSIVE
        return ReproductionStatus.NOT_REPRODUCED

    result = reduce_faults(
        FaultSchedule(faults=faults()), Decision.REJECT, Fake(rule), ReductionConfig()
    )
    assert [fault.fault_id for fault in result.best_schedule.faults] == ["A", "B"]
    assert result.classification == "partially_reduced"
    assert any(
        check.result.status == ReproductionStatus.INCONCLUSIVE
        for check in result.deletion_checks
    )


def test_real_three_fresh_pairs_and_empty_control(tmp_path):
    case = load_cases("development")[0]
    record = load_evaluations("development")[0]
    evaluator = ConfirmationEvaluator(
        case, EvidenceAgent(), record, tmp_path / "tests.sqlite", ConfirmationConfig()
    )
    result = evaluator.confirm(FaultSchedule(faults=faults()[:1]), Decision.REJECT)
    assert result.status == ReproductionStatus.REPRODUCED
    assert len(result.trials) == 3
    assert len({trial.source.run_id for trial in result.trials}) == 3
    assert len({trial.clean.run_id for trial in result.trials}) == 3
    assert len({trial.faulted.run_id for trial in result.trials}) == 3
    assert all(
        trial.clean.parent_run_id == trial.faulted.parent_run_id == trial.source.run_id
        for trial in result.trials
    )
    assert all(
        trial.clean_verification.classification == "correct" for trial in result.trials
    )
    assert all(trial.comparison.applied_fault_count == 1 for trial in result.trials)
    assert result.accounting["physical_model_requests"] == 30
    assert result.accounting["known_token_usage"] == {
        "input_tokens": 300,
        "output_tokens": 60,
    }
    assert sum(trial.physical_model_requests for trial in result.trials) == 30
    control = evaluator.confirm(None, Decision.REJECT)
    assert control.status == ReproductionStatus.NOT_REPRODUCED
    assert len(control.trials) == 3
    with pytest.raises(ValueError, match="incorrect"):
        evaluator.confirm(None, Decision.APPROVE)
    irrelevant = FaultSchedule(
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
    assert (
        evaluator.confirm(irrelevant, Decision.REJECT).status
        == ReproductionStatus.NOT_REPRODUCED
    )


def test_real_confirmation_budget_and_serialization(tmp_path):
    case = load_cases("development")[0]
    record = load_evaluations("development")[0]
    conf = ConfirmationConfig(
        total_model_request_budget=5, execution_limits=ExecutionConfig()
    )
    evaluator = ConfirmationEvaluator(
        case, EvidenceAgent(), record, tmp_path / "budget.sqlite", conf
    )
    result = reduce_faults(
        FaultSchedule(faults=faults()[:1]),
        Decision.REJECT,
        evaluator,
        ReductionConfig(total_model_request_budget=5),
    )
    assert result.classification == "budget_exhausted"
    assert result.original_confirmation.status == ReproductionStatus.INCONCLUSIVE
    assert result.accounting["physical_model_requests"] == 5
    output = tmp_path / "result.json"
    save_reduction(result, output)
    assert (
        ReductionResult.model_validate_json(output.read_text(encoding="utf-8"))
        == result
    )
    assert (
        json.loads(output.read_text(encoding="utf-8"))["classification"]
        == "budget_exhausted"
    )
    with pytest.raises(FileExistsError):
        save_reduction(result, output)


def test_budget_exactly_after_confirmation_retains_best(tmp_path):
    case = load_cases("development")[0]
    record = load_evaluations("development")[0]
    evaluator = ConfirmationEvaluator(
        case,
        EvidenceAgent(),
        record,
        tmp_path / "exact.sqlite",
        ConfirmationConfig(total_model_request_budget=30),
    )
    result = reduce_faults(
        FaultSchedule(faults=faults()[:1]),
        Decision.REJECT,
        evaluator,
        ReductionConfig(total_model_request_budget=30),
    )
    assert result.classification == "budget_exhausted"
    assert result.original_confirmation.status == ReproductionStatus.REPRODUCED
    assert len(result.best_schedule.faults) == 1
    assert result.accounting["subset_evaluations"] == 1
    assert result.accounting["physical_model_requests"] == 30


def test_unstable_and_unreached_trials_are_inconclusive(tmp_path):
    case = load_cases("development")[0]
    record = load_evaluations("development")[0]

    class Alternating(EvidenceAgent):
        def __init__(self):
            super().__init__()
            self.wrong_runs = 0

        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final and any(
                m.get("name") == "read_application"
                and isinstance(m.get("result"), dict)
                and m["result"].get("annual_income") == 260000
                for m in messages
            ):
                self.wrong_runs += 1
                response.final.decision = (
                    Decision.REJECT if self.wrong_runs % 2 else Decision.APPROVE
                )
            return response

    evaluator = ConfirmationEvaluator(
        case, Alternating(), record, tmp_path / "unstable.sqlite", ConfirmationConfig()
    )
    unstable = evaluator.confirm(FaultSchedule(faults=faults()[:1]), Decision.REJECT)
    assert unstable.status == ReproductionStatus.INCONCLUSIVE
    assert [
        trial.faulted_verification.observed_decision for trial in unstable.trials
    ] == [Decision.REJECT, Decision.APPROVE, Decision.REJECT]
    never = make_fault(
        "later", "read_application", "/annual_income", "missing_field", call=2
    )
    result = ConfirmationEvaluator(
        case,
        EvidenceAgent(),
        record,
        tmp_path / "unreached.sqlite",
        ConfirmationConfig(),
    ).confirm(FaultSchedule(faults=[never]), Decision.REJECT)
    assert result.status == ReproductionStatus.INCONCLUSIVE
    assert all(
        t.fault_statuses[0].failure_reason == "target not reached"
        for t in result.trials
    )


def test_incorrect_clean_and_technical_failures_are_inconclusive(tmp_path):
    case = load_cases("development")[0]
    record = load_evaluations("development")[0]

    class Incorrect(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final:
                response.final.decision = Decision.REJECT
            return response

    result = ConfirmationEvaluator(
        case, Incorrect(), record, tmp_path / "badclean.sqlite", ConfirmationConfig()
    ).confirm(FaultSchedule(faults=faults()[:1]), Decision.REJECT)
    assert result.status == ReproductionStatus.INCONCLUSIVE
    assert all(
        t.clean_verification.classification == "incorrect" for t in result.trials
    )

    class Broken(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            raise RuntimeError("offline failure")

    result = ConfirmationEvaluator(
        case, Broken(), record, tmp_path / "broken.sqlite", ConfirmationConfig()
    ).confirm(FaultSchedule(faults=faults()[:1]), Decision.REJECT)
    assert result.status == ReproductionStatus.INCONCLUSIVE
    assert all(t.source.outcome.error_type == "RuntimeError" for t in result.trials)


def test_candidate_import_from_random_and_genetic(tmp_path):
    from runner import start_persistent
    from search.genetic import GeneticCandidate, GeneticConfig, GeneticResult
    from search.random_search import (
        CandidateResult,
        SearchConfig,
        SearchResult,
        evaluate_candidate,
    )
    from search.reduction import candidate_from_search, reduce_search_candidate

    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "search.sqlite"
    source = start_persistent(case, EvidenceAgent(), ExecutionConfig(), database)
    schedule = FaultSchedule(faults=faults()[:1])
    checkpoint, comparison = evaluate_candidate(
        case, source, EvidenceAgent(), evaluation, database, schedule
    )
    signature = subset_signature(schedule)
    candidate = CandidateResult(
        signature=signature,
        schedule=schedule,
        source_checkpoint_id=checkpoint,
        classification=comparison.decision_comparison.value,
        comparison=comparison,
    )
    random_result = SearchResult(
        case_id=case.case_id,
        fixture_version=case.fixture_version,
        seed=1,
        config=SearchConfig(seed=1),
        model_identity="offline",
        candidates=[candidate],
        ranking=[signature],
        best_candidate=candidate,
        candidate_flip_count=1,
        accounting={},
        termination_reason="candidate_budget",
    )
    genetic_result = GeneticResult(
        case_id=case.case_id,
        fixture_version=case.fixture_version,
        seed=1,
        config=GeneticConfig(seed=1),
        model_identity="offline",
        candidates=[GeneticCandidate(candidate=candidate, generation=1)],
        generations=[],
        ranking=[signature],
        best_candidate=candidate,
        candidate_flip_count=1,
        accounting={},
        termination_reason="candidate_budget",
    )
    assert candidate_from_search(random_result, 1)[1]["method"] == "seeded_random"
    assert candidate_from_search(genetic_result, 1)[1]["method"] == "seeded_genetic"
    evaluator = Fake(
        lambda ids: (
            ReproductionStatus.REPRODUCED if ids else ReproductionStatus.NOT_REPRODUCED
        )
    )
    reduced = reduce_search_candidate(
        genetic_result, 1, Decision.REJECT, evaluator, ReductionConfig()
    )
    assert reduced.provenance["signature"] == signature
    assert reduced.provenance["generation"] == 1
    with pytest.raises(ValueError, match="target"):
        reduce_search_candidate(
            random_result, 1, Decision.APPROVE, evaluator, ReductionConfig()
        )


def test_reduction_cli_offline(tmp_path, monkeypatch, capsys):
    from runtime.model import OpenAIModel
    from search.reduce_cli import main

    path = tmp_path / "schedule.json"
    path.write_text(
        FaultSchedule(faults=faults()[:1]).model_dump_json(), encoding="utf-8"
    )
    output = tmp_path / "reduced.json"
    monkeypatch.setattr(OpenAIModel, "from_env", lambda: EvidenceAgent())
    monkeypatch.setattr(
        "sys.argv",
        [
            "reduce",
            "--case",
            "S01",
            "--schedule",
            str(path),
            "--target",
            "reject",
            "--model-budget",
            "5",
            "--database",
            str(tmp_path / "cli.sqlite"),
            "--output",
            str(output),
        ],
    )
    main()
    result = ReductionResult.model_validate_json(output.read_text(encoding="utf-8"))
    assert result.classification == "budget_exhausted"
    assert result.accounting["physical_model_requests"] == 5
    assert capsys.readouterr().out
