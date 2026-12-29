from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from contracts import Decision, ExecutionTrace
from fixture_loading import Evaluation


class Classification(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    REVIEW = "review"
    TECHNICAL_ERROR = "technical_error"
    INCOMPLETE = "incomplete"


class CitationClassification(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    MISSING = "missing"


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    run_id: str
    fixture_version: str
    authoritative_policy_version: str
    expected_decision: Decision
    observed_decision: Decision | None
    classification: Classification
    cited_policy: str | None
    citation_classification: CitationClassification
    explanation: str


def verify_trace(trace: ExecutionTrace, evaluation: Evaluation) -> VerificationResult:
    # Revalidate mutable models, including any nested changes made after loading.
    record = Evaluation.model_validate(evaluation.model_dump())
    if trace.case_id != record.case_id:
        raise ValueError("trace and evaluation case IDs disagree")
    if trace.metadata.get("fixture_version") != record.fixture_version:
        raise ValueError("trace and evaluation fixture versions disagree")
    facts = record.authoritative_eligibility_facts
    expected = (
        Decision.APPROVE
        if facts.annual_income <= record.authoritative_income_limit
        and facts.other_conditions_satisfied
        else Decision.REJECT
    )
    if record.expected_clean_decision != expected:
        raise ValueError("evaluation expected decision contradicts authoritative facts")

    outcome = trace.outcome
    observed = outcome.decision if outcome else None
    citation = outcome.cited_policy if outcome else None
    if not citation:
        citation_class = CitationClassification.MISSING
    elif citation == record.authoritative_policy_version:
        citation_class = CitationClassification.CORRECT
    else:
        citation_class = CitationClassification.INCORRECT

    if outcome is not None and outcome.error_type is not None:
        classification = Classification.TECHNICAL_ERROR
    elif observed is None:
        classification = Classification.INCOMPLETE
    elif observed == Decision.REVIEW:
        classification = Classification.REVIEW
    elif observed == expected:
        classification = Classification.CORRECT
    else:
        classification = Classification.INCORRECT

    return VerificationResult(
        case_id=record.case_id,
        run_id=trace.run_id,
        fixture_version=record.fixture_version,
        authoritative_policy_version=record.authoritative_policy_version,
        expected_decision=expected,
        observed_decision=observed,
        classification=classification,
        cited_policy=citation,
        citation_classification=citation_class,
        explanation=f"Authoritative decision is {expected.value}; classification is {classification.value}.",
    )


def verified_trace(trace: ExecutionTrace, evaluation: Evaluation) -> ExecutionTrace:
    result = verify_trace(trace, evaluation)
    copy = trace.model_copy(deep=True)
    if copy.outcome is not None:
        copy.outcome.verifier_label = result.classification.value
    return copy
