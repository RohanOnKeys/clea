import pytest
from pydantic import ValidationError

from experiments import ScriptedModel, load_experiment, make_config, run_experiment
from experiments.engine import SearchRecord, select_candidate, summarize
from fixture_loading import load_cases, load_evaluations
from runner import start_persistent
from runtime.model import ExecutionConfig, TransientModelError
from search import BudgetAdapter


def config(tmp_path, **kwargs):
    values = {
        "experiment_id": "offline",
        "profile": "custom",
        "case_ids": ("S03",),
        "seeds": (7,),
        "model_identity": ScriptedModel.model,
        "output_directory": str(tmp_path / "run"),
        "execution_source": "scripted",
        "method_request_ceiling": 50,
        "global_request_budget": 200,
        "candidate_budget": 2,
        "screening_repeats": 1,
    }
    values.update(kwargs)
    return make_config(**values)


def test_profiles_and_fixture_freezing(tmp_path):
    full = config(
        tmp_path,
        profile="full",
        case_ids=("S03", "S04", "S05", "S06", "S07", "S08"),
        seeds=None,
    )
    assert full.seeds == (7, 42) and full.candidate_budget == 2
    reduced = config(
        tmp_path, profile="reduced", case_ids=("S03", "S05", "S06"), seeds=None
    )
    assert reduced.seeds == (7,) and reduced.class_balance == {
        "approve": 2,
        "reject": 1,
    }
    assert set(reduced.fixture_fingerprints) == {"S03", "S05", "S06"}
    with pytest.raises(ValueError):
        config(tmp_path, case_ids=("S01",))
    with pytest.raises(ValidationError):
        config(tmp_path, profile="reduced", case_ids=("S03",))
    with pytest.raises(ValidationError):
        config(
            tmp_path,
            profile="full",
            case_ids=("S03",),
            execution_source="live",
            global_request_budget=None,
        )


def test_complete_scripted_experiment_and_evidence(tmp_path):
    from replay import load_bundle

    cfg = config(tmp_path)
    result = run_experiment(cfg, ScriptedModel())
    assert result.status == "completed" and result.error_type is None
    assert result.screening[0].eligible
    assert all(
        item.status == "completed" and item.candidate_evaluations == 2
        for item in result.searches
    )
    assert all(item.initial_parity is True for item in result.searches)
    assert all(item.confirmation_status == "confirmed_flip" for item in result.searches)
    assert all(len(item.confirmation.trials) == 3 for item in result.searches)
    assert result.accounting["physical_model_requests"] == (
        result.accounting["screening_model_requests"]
        + result.accounting["search_model_requests"]
        + result.accounting["confirmation_model_requests"]
    )
    assert result.accounting["shared_source_requests_in_screening"] == 4
    assert (
        result.accounting["missing_usage_requests"]
        == result.accounting["physical_model_requests"]
    )
    assert result.summary["methods"]["random"]["primary_numerator"] == 1
    assert result.summary["methods"]["random"]["primary_denominator"] == 1
    assert result.summary["matched_comparison"]["genetic"]["denominator"] == 1
    assert result.evidence["confirmed"]
    assert (
        load_bundle(tmp_path / "run" / result.evidence["path"]).payload.confirmation
        is not None
    )
    assert load_experiment(tmp_path / "run" / "result.json") == result
    assert (tmp_path / "run" / "config.json").is_file()
    assert list((tmp_path / "run" / "screening").glob("*.json"))
    with pytest.raises(FileExistsError):
        run_experiment(cfg, ScriptedModel())


def test_partial_global_budget_and_artifacts(tmp_path):
    cfg = config(tmp_path, global_request_budget=5)
    result = run_experiment(cfg, ScriptedModel())
    assert result.status == "partial"
    assert result.accounting["physical_model_requests"] == 5
    assert any(
        item.status in ("incomplete", "not_started_budget") for item in result.searches
    )
    assert result.summary["matched_comparison"]["random"]["denominator"] == 0
    assert (tmp_path / "run" / "status.json").is_file()
    assert (tmp_path / "run" / "result.json").is_file()


def test_screening_budget_exhaustion_is_partial(tmp_path):
    cfg = config(tmp_path, screening_repeats=3, global_request_budget=5)
    result = run_experiment(cfg, ScriptedModel())
    assert result.status == "partial"
    assert "screening_budget_exhaustion" in result.screening[0].exclusions
    assert result.accounting["physical_model_requests"] == 5


def test_four_initial_schedules_match(tmp_path):
    result = run_experiment(config(tmp_path, candidate_budget=4), ScriptedModel())
    assert result.status == "completed"
    assert len(result.searches[0].initial_signatures) == 4
    assert (
        result.searches[0].initial_signatures == result.searches[1].initial_signatures
    )
    assert result.accounting["confirmation_model_requests"] == (
        result.accounting["confirmation_source_requests"]
        + result.accounting["confirmation_continuation_requests"]
    )


def test_interruption_preserves_candidate_artifact(tmp_path, monkeypatch):
    from experiments import engine
    from search.random_search import CandidateResult

    def interrupted(*args, on_candidate, **kwargs):
        from contracts import Fault
        from runner.branching import FaultSchedule

        fault = Fault(
            fault_id="a",
            target_tool="read_application",
            call_number=1,
            field="/annual_income",
            operation="value_corruption",
            parameters={"replacement": 1},
            seed=1,
        )
        on_candidate(
            CandidateResult(
                schedule=FaultSchedule(faults=[fault]),
                source_checkpoint_id="checkpoint",
                signature="test",
                classification="evaluation_error",
            )
        )
        raise RuntimeError("interrupted")

    monkeypatch.setattr(engine, "execute_search", interrupted)
    result = run_experiment(config(tmp_path), ScriptedModel())
    assert result.status == "partial" and result.error_type == "RuntimeError"
    assert result.searches[0].candidate_evaluations == 1
    assert list((tmp_path / "run" / "searches").glob("*-candidate-0001.json"))


def test_balanced_order_and_equal_limits(tmp_path):
    cfg = config(
        tmp_path, case_ids=("S03", "S04"), candidate_budget=1, global_request_budget=400
    )
    result = run_experiment(cfg, ScriptedModel())
    ordered = sorted(
        (r for r in result.searches if r.execution_order),
        key=lambda r: r.execution_order,
    )
    assert [(r.case_id, r.method) for r in ordered] == [
        ("S03", "random"),
        ("S03", "genetic"),
        ("S04", "genetic"),
        ("S04", "random"),
    ]
    for record in ordered:
        source_calls = (
            next(s for s in result.screening if s.case_id == record.case_id)
            .runs[0]
            .trace.outcome.model_calls
        )
        assert (
            record.result["config"]["total_model_request_budget"]
            == source_calls + cfg.method_request_ceiling
        )


def test_screening_exclusions(tmp_path):
    class Review(ScriptedModel):
        def request(self, messages, timeout_seconds):
            from runtime.model import ModelResponse

            return ModelResponse.model_validate(
                {"final": {"decision": "review", "cited_policy": None, "evidence": []}}
            )

    cfg = config(tmp_path, screening_repeats=3)
    result = run_experiment(cfg, Review())
    assert not result.screening[0].eligible
    assert "review" in result.screening[0].exclusions
    assert all(r.status == "excluded" for r in result.searches)
    assert result.summary["methods"]["random"]["primary_denominator"] == 0


def test_retry_counts_and_nested_budget(tmp_path):
    class Retry(ScriptedModel):
        def __init__(self):
            self.first = True

        def request(self, messages, timeout_seconds):
            if self.first:
                self.first = False
                raise TransientModelError("retry")
            return super().request(messages, timeout_seconds)

    guard = BudgetAdapter(Retry(), 2)
    nested = BudgetAdapter(guard, 10)
    trace = start_persistent(
        load_cases("heldout")[0], nested, ExecutionConfig(), tmp_path / "retry.sqlite"
    )
    assert guard.requests == nested.requests == 2
    assert guard.retries == nested.retries == 1
    assert trace.outcome.model_calls == 2
    assert trace.outcome.error_type == "GlobalModelBudgetExceeded"


def test_candidate_tie_break_and_summary(tmp_path):
    cfg = config(tmp_path)

    def candidate(name, faults, observed):
        return {
            "signature": name,
            "classification": "candidate_decision_flip",
            "schedule": {"faults": [{}] * faults},
            "comparison": {
                "execution_validity": "valid",
                "clean_verification": {"classification": "correct"},
                "faulted_verification": {
                    "classification": "incorrect",
                    "observed_decision": observed,
                },
                "applied_fault_count": faults,
                "failed_faults": [],
            },
        }

    record = SearchRecord(
        case_id="S03",
        seed=7,
        method="random",
        status="completed",
        candidate_evaluations=3,
        initial_parity=True,
        confirmation_status="confirmed_flip",
        result={
            "candidates": [
                candidate("large", 2, "reject"),
                candidate("first", 1, "reject"),
                candidate("next", 1, "approve"),
            ]
        },
    )
    assert select_candidate(record)[2]["signature"] == "first"
    other = SearchRecord(
        case_id="S03",
        seed=7,
        method="genetic",
        status="completed",
        candidate_evaluations=1,
        initial_parity=True,
        confirmation_status="not_attempted_budget",
        result={"candidates": [{"candidate": candidate("g", 1, "reject")}]},
    )
    summary = summarize(cfg, [], [record, other])
    assert summary["methods"]["random"]["false_rejections"] == 2
    assert summary["methods"]["random"]["false_approvals"] == 1
    assert summary["methods"]["random"]["primary_numerator"] == 1
    assert summary["methods"]["random"]["primary_denominator"] == 1
    assert summary["matched_comparison"]["random"]["denominator"] == 0


def test_no_candidate_and_budget_confirmation(tmp_path):
    from experiments.engine import confirm_candidate
    from search import BudgetAdapter

    case, evaluation = load_cases("heldout")[0], load_evaluations("heldout")[0]
    cfg = config(tmp_path)
    record = SearchRecord(
        case_id=case.case_id,
        seed=7,
        method="random",
        status="completed",
        result={"candidates": []},
    )
    assert (
        confirm_candidate(
            case,
            evaluation,
            BudgetAdapter(ScriptedModel(), 1),
            tmp_path / "x.sqlite",
            cfg,
            record,
        )
        is None
    )
    assert record.confirmation_status == "no_candidate"


def test_sensitive_response_never_saved(tmp_path, monkeypatch):
    secret = "sk-demo-secret-123456"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    class Leaky(ScriptedModel):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final:
                response.final.evidence = [secret]
            return response

    result = run_experiment(config(tmp_path), Leaky())
    assert "technical_failure" in result.screening[0].exclusions
    for path in (tmp_path / "run").rglob("*"):
        if path.is_file():
            assert secret.encode() not in path.read_bytes()


def test_source_fingerprint_detects_disk_mutation(tmp_path):
    from experiments.provenance import SourceProvenance, capture_source, validate_source

    root = tmp_path / "source"
    (root / "src").mkdir(parents=True)
    (root / "fixtures").mkdir()
    (root / "src" / "sample.py").write_text("x = 1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (root / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    snapshot = capture_source(root)
    validate_source(snapshot, root)
    bad = snapshot.model_dump()
    bad["lockfile_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="provenance"):
        SourceProvenance.model_validate(bad)
    (root / "src" / "sample.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source files"):
        validate_source(snapshot, root)


def test_new_run_from_legacy_config_captures_current_provenance(tmp_path):
    legacy = config(tmp_path, global_request_budget=1).model_copy(
        update={"source_provenance": None}
    )
    result = run_experiment(legacy, ScriptedModel())
    assert legacy.source_provenance is None
    assert result.config.source_provenance is not None
    assert result.config.source_provenance.lockfile_sha256
    assert result.status == "partial"


def test_mutated_loaded_function_marks_experiment_and_preserves_screening(
    tmp_path, monkeypatch
):
    from experiments import engine

    class Mutating(ScriptedModel):
        changed = False

        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if not self.changed:
                self.changed = True
                monkeypatch.setattr(engine, "select_candidate", lambda _: None)
            return response

    result = run_experiment(config(tmp_path), Mutating())
    assert result.status == "provenance_compromised"
    assert result.error_type == "ProvenanceChanged"
    assert len(result.screening) == 1
    assert (tmp_path / "run" / "screening" / "S03.json").is_file()
    assert (tmp_path / "run" / "result.json").is_file()
    assert result.config.source_provenance.lockfile_sha256
    assert result.config.source_provenance.loaded_function_bytecode
    from analytics import build_report

    assert (
        build_report(result).experiment_overview["source_provenance_status"]
        == "compromised"
    )
