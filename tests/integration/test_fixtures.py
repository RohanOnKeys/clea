import json
import shutil

import pytest
from pydantic import ValidationError

from fixture_loading import load_case, load_cases, load_evaluations
from fixture_loading.loader import ROOT
from runner import run_case


def test_dataset_and_clean_runs():
    development = load_cases("development")
    heldout = load_cases("heldout")
    assert [c.case_id for c in development] == ["S01", "S02"]
    assert [c.case_id for c in heldout] == [f"S{i:02}" for i in range(3, 9)]
    assert len({c.case_id for c in development + heldout}) == 8
    for split, cases in (("development", development), ("heldout", heldout)):
        evaluation = {e.case_id: e for e in load_evaluations(split)}
        for case in cases:
            record = evaluation[case.case_id]
            assert case.fixture_version == record.fixture_version
            assert (
                case.synthetic_inputs["application"]
                == record.authoritative_eligibility_facts.model_dump()
            )
            assert (
                case.synthetic_inputs["policy_index"]["current_version"]
                == record.authoritative_policy_version
            )
            assert run_case(case).outcome.decision == record.expected_clean_decision
            assert "expected" not in json.dumps(case.model_dump()).lower()


def test_independent_instances():
    first = load_cases("development")
    second = load_cases("development")
    first[0].synthetic_inputs["application"]["annual_income"] = 1
    assert second[0].synthetic_inputs["application"]["annual_income"] == 240000


def test_load_case_is_independent_of_evaluation(tmp_path):
    path = ROOT / "cases" / "development" / "S01.json"
    assert load_case(path).case_id == "S01"
    with pytest.raises(FileNotFoundError):
        load_case(tmp_path / "missing.json")


@pytest.fixture
def fixture_copy(tmp_path):
    shutil.copytree(ROOT, tmp_path / "fixtures")
    return tmp_path / "fixtures"


def test_invalid_domain_and_json(fixture_copy):
    path = fixture_copy / "cases" / "development" / "S01.json"
    data = json.loads(path.read_text())
    data["synthetic_inputs"]["application"]["annual_income"] = -1
    path.write_text(json.dumps(data))
    with pytest.raises(ValidationError):
        load_case(path)
    path.write_text("{")
    with pytest.raises(ValidationError):
        load_case(path)


def test_version_and_missing_evaluation(fixture_copy):
    path = fixture_copy / "evaluation" / "development" / "S01.json"
    data = json.loads(path.read_text())
    data["fixture_version"] = "2"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="versions disagree"):
        load_evaluations("development", fixture_copy)
    path.unlink()
    with pytest.raises(ValueError, match="IDs disagree"):
        load_evaluations("development", fixture_copy)


def test_duplicate_across_splits(fixture_copy):
    shutil.copy(
        fixture_copy / "cases" / "development" / "S01.json",
        fixture_copy / "cases" / "heldout" / "S01.json",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_cases("development", fixture_copy)
