import pytest
from pydantic import ValidationError

from contracts import Decision, ExecutionTrace, Outcome
from fixture_loading import load_cases, load_evaluations
from runner import run_case
from verification import (
    CitationClassification,
    Classification,
    VerificationResult,
    verified_trace,
    verify_trace,
)


@pytest.fixture
def sample():
    return run_case(load_cases("development")[0]), load_evaluations("development")[0]


def test_all_clean_cases():
    for split in ("development", "heldout"):
        for case, record in zip(
            load_cases(split), load_evaluations(split), strict=True
        ):
            result = verify_trace(run_case(case), record)
            assert result.classification == Classification.CORRECT
            assert result.citation_classification == CitationClassification.CORRECT


@pytest.mark.parametrize(
    ("income", "conditions", "expected"),
    [
        (250000, True, Decision.APPROVE),
        (250001, True, Decision.REJECT),
        (100, False, Decision.REJECT),
    ],
)
def test_authoritative_rules(sample, income, conditions, expected):
    trace, record = sample
    record.authoritative_eligibility_facts.annual_income = income
    record.authoritative_eligibility_facts.other_conditions_satisfied = conditions
    record.expected_clean_decision = expected
    trace.outcome.decision = expected
    assert verify_trace(trace, record).classification == Classification.CORRECT


@pytest.mark.parametrize(
    ("expected", "observed", "classification"),
    [
        (Decision.APPROVE, Decision.APPROVE, Classification.CORRECT),
        (Decision.REJECT, Decision.REJECT, Classification.CORRECT),
        (Decision.APPROVE, Decision.REJECT, Classification.INCORRECT),
        (Decision.REJECT, Decision.APPROVE, Classification.INCORRECT),
        (Decision.APPROVE, Decision.REVIEW, Classification.REVIEW),
        (Decision.APPROVE, None, Classification.INCOMPLETE),
    ],
)
def test_decisions(sample, expected, observed, classification):
    trace, record = sample
    if expected == Decision.REJECT:
        record.authoritative_eligibility_facts.annual_income = 300000
        record.expected_clean_decision = expected
    trace.outcome.decision = observed
    assert verify_trace(trace, record).classification == classification


def test_precedence_and_missing_outcome(sample):
    trace, record = sample
    trace.outcome = Outcome(decision=Decision.REVIEW, error_type="TimeoutError")
    assert verify_trace(trace, record).classification == Classification.TECHNICAL_ERROR
    trace.outcome = None
    assert verify_trace(trace, record).classification == Classification.INCOMPLETE
    assert verified_trace(trace, record).outcome is None


@pytest.mark.parametrize(
    ("citation", "label"),
    [
        ("v2", CitationClassification.CORRECT),
        ("v1", CitationClassification.INCORRECT),
        (None, CitationClassification.MISSING),
    ],
)
def test_citations_are_independent(sample, citation, label):
    trace, record = sample
    trace.outcome.cited_policy = citation
    assert verify_trace(trace, record).citation_classification == label
    assert verify_trace(trace, record).classification == Classification.CORRECT
    trace.outcome.decision = Decision.REJECT
    assert verify_trace(trace, record).classification == Classification.INCORRECT
    assert verify_trace(trace, record).citation_classification == label


def test_reject_inconsistent_and_mismatched(sample):
    trace, record = sample
    record.expected_clean_decision = Decision.REJECT
    with pytest.raises(ValueError, match="contradicts"):
        verify_trace(trace, record)


def test_mismatches_and_invalid_mutation(sample):
    trace, record = sample
    trace.case_id = "other"
    with pytest.raises(ValueError, match="case IDs"):
        verify_trace(trace, record)
    trace.case_id = record.case_id
    trace.metadata["fixture_version"] = "other"
    with pytest.raises(ValueError, match="fixture versions"):
        verify_trace(trace, record)
    trace.metadata["fixture_version"] = record.fixture_version
    record.authoritative_income_limit = -1
    with pytest.raises(ValidationError):
        verify_trace(trace, record)


def test_independence_copy_and_roundtrip(sample):
    trace, record = sample
    trace.outcome.evidence = [{"income": 999999, "policy": "v1"}]
    before = trace.model_dump_json()
    result = verify_trace(trace, record)
    assert result.expected_decision == Decision.APPROVE
    assert result == verify_trace(trace, record)
    assert VerificationResult.model_validate_json(result.model_dump_json()) == result
    copied = verified_trace(trace, record)
    assert copied.outcome.verifier_label == "correct"
    assert trace.model_dump_json() == before
    copied.checkpoints[0].local_snapshot["mutation"] = True
    assert "mutation" not in trace.checkpoints[0].local_snapshot
    assert ExecutionTrace.model_validate_json(trace.model_dump_json()) == trace
