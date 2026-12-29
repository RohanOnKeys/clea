from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contracts import Case, Decision

Split = Literal["development", "heldout"]
ROOT = Path(__file__).resolve().parents[2] / "fixtures"
NonEmpty = Annotated[str, Field(min_length=1, strict=True)]
Amount = Annotated[int, Field(ge=0, strict=True)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Application(_Strict):
    annual_income: Amount
    other_conditions_satisfied: bool = Field(strict=True)


class Policy(_Strict):
    income_limit: Amount


class PolicyIndex(_Strict):
    current_version: NonEmpty
    search_results: list[NonEmpty] = Field(min_length=1)


class Inputs(_Strict):
    application: Application
    policy_index: PolicyIndex
    policies: dict[NonEmpty, Policy]

    @model_validator(mode="after")
    def validate_versions(self):
        versions = self.policy_index.search_results
        if len(set(versions)) != len(versions) or set(versions) != set(self.policies):
            raise ValueError("search results must list each policy exactly once")
        if self.policy_index.current_version not in self.policies:
            raise ValueError("current policy must exist")
        return self


class _CaseFixture(_Strict):
    case_id: NonEmpty
    question: NonEmpty
    synthetic_inputs: Inputs
    fixture_version: NonEmpty


class Evaluation(_Strict):
    case_id: NonEmpty
    fixture_version: NonEmpty
    expected_clean_decision: Decision
    authoritative_policy_version: NonEmpty
    authoritative_income_limit: Amount
    authoritative_eligibility_facts: Application
    expected_decision_rationale: NonEmpty


def _directory(root: Path, kind: str, split: Split) -> Path:
    if split not in ("development", "heldout"):
        raise ValueError(f"invalid split: {split}")
    directory = Path(root) / kind / split
    if not directory.is_dir():
        raise FileNotFoundError(f"fixture directory missing: {directory}")
    return directory


def _paths(root: Path, kind: str, split: Split) -> list[Path]:
    directory = _directory(root, kind, split)
    paths = sorted(directory.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no fixture files in {directory}")
    return paths


def _case(path: Path) -> Case:
    fixture = _CaseFixture.model_validate_json(path.read_text(encoding="utf-8"))
    if path.stem != fixture.case_id:
        raise ValueError(f"case ID does not match filename: {path}")
    return Case.model_validate(fixture.model_dump())


def load_case(path: str | Path) -> Case:
    return _case(Path(path))


def load_cases(split: Split, root: Path = ROOT) -> list[Case]:
    cases = [_case(path) for path in _paths(root, "cases", split)]
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("duplicate case IDs")
    other = "heldout" if split == "development" else "development"
    other_ids = {_case(path).case_id for path in _paths(root, "cases", other)}
    if {case.case_id for case in cases} & other_ids:
        raise ValueError("duplicate case IDs across splits")
    return sorted(cases, key=lambda case: case.case_id)


def load_evaluations(split: Split, root: Path = ROOT) -> list[Evaluation]:
    records = []
    for path in _paths(root, "evaluation", split):
        record = Evaluation.model_validate_json(path.read_text(encoding="utf-8"))
        if path.stem != record.case_id:
            raise ValueError(f"evaluation ID does not match filename: {path}")
        records.append(record)
    cases = {case.case_id: case for case in load_cases(split, root)}
    if len({record.case_id for record in records}) != len(records):
        raise ValueError("duplicate evaluation IDs")
    if set(cases) != {record.case_id for record in records}:
        raise ValueError("case and evaluation IDs disagree")
    for record in records:
        if record.fixture_version != cases[record.case_id].fixture_version:
            raise ValueError(f"fixture versions disagree for {record.case_id}")
    return sorted(records, key=lambda record: record.case_id)
