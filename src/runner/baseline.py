from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from contracts import Case, ExecutionTrace
from fixture_loading import Evaluation
from runtime.model import ExecutionConfig, ModelAdapter
from verification import (
    Classification,
    VerificationResult,
    verified_trace,
    verify_trace,
)

from .graph import start_persistent


class Stability(StrEnum):
    CONSISTENTLY_CORRECT = "consistently_correct"
    CONSISTENTLY_INCORRECT = "consistently_incorrect"
    INCONSISTENT = "inconsistent"
    REVIEW = "review"
    TECHNICAL_FAILURE = "technical_failure"
    INCOMPLETE = "incomplete"


class BaselineRun(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_identity: str
    fixture_version: str
    limits: ExecutionConfig
    raw_trace: ExecutionTrace
    verified_trace: ExecutionTrace
    verification: VerificationResult


class CaseBaseline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    stability: Stability
    runs: list[BaselineRun] = Field(min_length=1)


class BaselineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cases: list[CaseBaseline] = Field(min_length=1)


def _stability(runs: list[BaselineRun]) -> Stability:
    labels = {run.verification.classification for run in runs}
    mapping = {
        Classification.CORRECT: Stability.CONSISTENTLY_CORRECT,
        Classification.INCORRECT: Stability.CONSISTENTLY_INCORRECT,
        Classification.REVIEW: Stability.REVIEW,
        Classification.TECHNICAL_ERROR: Stability.TECHNICAL_FAILURE,
        Classification.INCOMPLETE: Stability.INCOMPLETE,
    }
    return mapping[next(iter(labels))] if len(labels) == 1 else Stability.INCONSISTENT


def run_baseline(
    cases: list[Case],
    evaluations: list[Evaluation],
    adapter: ModelAdapter,
    config: ExecutionConfig,
    database: str | Path,
    *,
    model_identity: str,
    repeats: int = 1,
) -> BaselineResult:
    if not model_identity or type(repeats) is not int or repeats < 1 or not cases:
        raise ValueError(
            "a model identity, cases and positive repeat count are required"
        )
    actual_model = getattr(adapter, "model", None)
    if actual_model is not None and actual_model != model_identity:
        raise ValueError("model identity does not match adapter")
    records = {item.case_id: item for item in evaluations}
    if len(records) != len(evaluations) or len({case.case_id for case in cases}) != len(
        cases
    ):
        raise ValueError("duplicate case or evaluation IDs")
    for case in cases:
        if (
            case.case_id not in records
            or case.fixture_version != records[case.case_id].fixture_version
        ):
            raise ValueError("missing or incompatible evaluation record")
        # Validate the evaluation before making any model calls.
        verify_trace(
            ExecutionTrace(
                run_id="validation",
                case_id=case.case_id,
                metadata={"fixture_version": case.fixture_version},
            ),
            records[case.case_id],
        )
    summaries = []
    for case in cases:
        runs = []
        for _ in range(repeats):
            trace = start_persistent(case, adapter, config, database)
            result = verify_trace(trace, records[case.case_id])
            runs.append(
                BaselineRun(
                    model_identity=model_identity,
                    fixture_version=case.fixture_version,
                    limits=config,
                    raw_trace=trace,
                    verified_trace=verified_trace(trace, records[case.case_id]),
                    verification=result,
                )
            )
        summaries.append(
            CaseBaseline(case_id=case.case_id, stability=_stability(runs), runs=runs)
        )
    return BaselineResult(cases=summaries)


def save_baseline(result: BaselineResult, path: str | Path) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(result.model_dump_json(indent=2) + "\n")
