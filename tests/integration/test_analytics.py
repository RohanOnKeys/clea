import json
import shutil

import pytest

from analytics import (
    build_fragility_matrix,
    build_report,
    load_analytics,
    load_confirmation,
    load_experiment_artifacts,
    load_reduction,
    load_replay,
    save_analytics,
    save_matrix_csv,
    search_comparison,
)
from contracts import Decision, Fault
from experiments import ScriptedModel, make_config, run_experiment
from fixture_loading import load_cases, load_evaluations
from replay import ReplayConfig, fresh_replay, load_bundle
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig
from safeguards import (
    evaluate_mitigation,
    export_mitigation_bundles,
    load_mitigation,
    save_mitigation,
)
from search.reduction import ReductionConfig, reduce_faults, save_reduction
from search.reproduction import ConfirmationConfig, ConfirmationEvaluator


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    root = tmp_path_factory.mktemp("analytics")
    adapter = ScriptedModel()
    cfg = make_config(
        experiment_id="test",
        profile="custom",
        case_ids=("S03",),
        model_identity=adapter.model,
        output_directory=str(root / "experiment"),
        execution_source="scripted",
        method_request_ceiling=80,
        global_request_budget=400,
        candidate_budget=4,
        screening_repeats=1,
    )
    assert run_experiment(cfg, adapter).status == "completed"
    case, evaluation = load_cases("development")[0], load_evaluations("development")[0]
    fault = Fault(
        fault_id="stale",
        target_tool="get_policy_index",
        call_number=1,
        field="/current_version",
        operation="stale_lookup",
        parameters={"replacement_version": "v1"},
        seed=7,
    )
    schedule = FaultSchedule(faults=[fault])
    evaluator = ConfirmationEvaluator(
        case, adapter, evaluation, root / "reduction.sqlite", ConfirmationConfig()
    )
    reduction = reduce_faults(schedule, Decision.REJECT, evaluator, ReductionConfig())
    save_reduction(reduction, root / "reduction.json")
    mitigation = evaluate_mitigation(
        case,
        evaluation,
        schedule,
        adapter,
        root / "mitigation.sqlite",
        global_request_budget=200,
    )
    save_mitigation(mitigation, root / "mitigation.json")
    export_mitigation_bundles(mitigation, root / "mitigation.sqlite", root / "bundles")
    return root


def test_metrics_and_fragility_reconcile(evidence):
    exp = load_experiment_artifacts(evidence / "experiment")
    report = build_report(exp)
    assert report.experiment_overview["candidate_evaluations"] == 8
    assert report.experiment_overview["confirmed_case_seed_method_pairs"] == 2
    assert report.search_comparison["matched_denominator"] == 1
    assert report.search_comparison["matched_counts"]["both"] == 1
    assert (
        sum(c.attempted for c in report.fragility_matrix) + len(report.multi_fault) == 8
    )
    assert all(
        c.error_rate == (c.wrong / c.valid if c.valid else None)
        for c in report.fragility_matrix
    )
    assert any(c.review for c in report.fragility_matrix)
    assert any(c.status == "unsupported" for c in report.fragility_matrix)
    assert any(c.status == "untested" for c in report.fragility_matrix)
    assert report.human_impact["false_rejection"] == 2
    assert (
        report.execution_accounting["missing_usage_requests"]
        == report.execution_accounting["physical_model_requests"]
    )


def test_duplicate_candidate_and_matched_incomplete(evidence):
    exp = load_experiment_artifacts(evidence / "experiment")
    duplicate = exp.model_copy(deep=True)
    record = duplicate.searches[0]
    record.result["candidates"].append(record.result["candidates"][0])
    record.candidate_evaluations += 1
    with pytest.raises(ValueError, match="duplicate"):
        build_fragility_matrix(duplicate)
    exp.searches[0].confirmation_status = "inconclusive"
    exp.searches[0].confirmation = None
    matched = search_comparison(exp)
    assert matched["matched_denominator"] == 0
    assert matched["matched_counts"]["incomplete_or_unavailable"] == 1


def test_duplicate_confirmation_trial_is_rejected(evidence):
    exp = load_experiment_artifacts(evidence / "experiment").model_copy(deep=True)
    confirmation = next(r.confirmation for r in exp.searches if r.confirmation)
    confirmation.trials[1] = confirmation.trials[0].model_copy(deep=True)
    with pytest.raises(ValueError, match="duplicate"):
        build_report(exp)


def test_claimed_population_parity_is_validated(evidence):
    exp = load_experiment_artifacts(evidence / "experiment").model_copy(deep=True)
    exp.searches[1].initial_signatures[0] = "tampered"
    with pytest.raises(ValueError, match="initial"):
        build_report(exp)


def test_fixture_fingerprint_mismatch_is_rejected(evidence):
    exp = load_experiment_artifacts(evidence / "experiment").model_copy(deep=True)
    exp.config = exp.config.model_copy(
        update={"fixture_fingerprints": {"S03": "wrong"}}
    )
    with pytest.raises(ValueError, match="fingerprint"):
        build_report(exp)


def test_configuration_and_result_tampering_rejected(evidence, tmp_path):
    copy = tmp_path / "experiment"
    shutil.copytree(evidence / "experiment", copy)
    cfg = copy / "config.json"
    cfg.write_text(cfg.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="digest"):
        load_experiment_artifacts(copy)
    shutil.copyfile(evidence / "experiment" / "config.json", cfg)
    data_path = copy / "result.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    data["searches"][0]["result"]["seed"] = 999
    data_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="settings"):
        load_experiment_artifacts(copy)


def test_reduction_mitigation_and_playback(evidence, tmp_path):
    exp = load_experiment_artifacts(evidence / "experiment")
    reduction = load_reduction(evidence / "reduction.json")
    mitigation = load_mitigation(evidence / "mitigation.json")
    bundle = load_bundle(evidence / "bundles" / "guarded-001.json")
    report = build_report(
        exp,
        reductions=[reduction],
        mitigations=[mitigation],
        bundles=[bundle],
        references={"experiment": "experiment", "bundle:0": "bundles/guarded-001.json"},
    )
    assert report.reductions[0]["classification"] == "original_already_1_minimal"
    assert report.reductions[0]["reduction_percentage"] == 0
    assert report.mitigations[0]["wrong_before"] == 3
    assert report.mitigations[0]["wrong_after"] == 0
    assert report.mitigations[0]["comparable_pairs"] == 3
    assert report.mitigations[0]["split"] == "development"
    assert report.experiment_overview["selected_cases"] == ["S03"]
    assert report.evidence[0]["evidence_kind"] == "recorded_playback"
    assert report.evidence[0]["reference"] == "bundles/guarded-001.json"
    replay = fresh_replay(
        bundle,
        ScriptedModel(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "fresh",
    )
    parsed = load_replay(tmp_path / "fresh" / "replay.json", bundle)
    assert parsed == replay
    mixed = build_report(exp, bundles=[bundle], replays=[parsed])
    assert [x["evidence_kind"] for x in mixed.evidence] == [
        "recorded_playback",
        "fresh_replay",
    ]
    assert mixed.evidence[1]["execution_source"] == "unavailable"
    assert mixed.evidence[1]["recorded_execution_source"] == "scripted"
    assert mixed.execution_accounting == exp.accounting


def test_roundtrip_csv_and_exclusive_output(evidence, tmp_path):
    exp_path = evidence / "experiment" / "result.json"
    before = exp_path.read_bytes()
    report = build_report(load_experiment_artifacts(evidence / "experiment"))
    output = tmp_path / "analytics.json"
    csv_path = tmp_path / "matrix.csv"
    save_analytics(report, output)
    save_matrix_csv(report, csv_path)
    assert load_analytics(output) == report
    assert len(csv_path.read_text(encoding="utf-8").splitlines()) == 13
    with pytest.raises(FileExistsError):
        save_analytics(report, output)
    with pytest.raises(FileExistsError):
        save_matrix_csv(report, csv_path)
    with pytest.raises(ValueError, match="relative"):
        build_report(
            load_experiment_artifacts(evidence / "experiment"),
            references={"experiment": "../other"},
        )
    assert exp_path.read_bytes() == before


@pytest.mark.parametrize(
    "mutation",
    [
        "false_approvals",
        "confirmed_pairs",
        "matrix_rate",
        "physical_requests",
        "matched",
        "token_usage",
        "protocol_counts",
    ],
)
def test_inconsistent_analytics_aggregates_are_rejected(evidence, tmp_path, mutation):
    from pydantic import ValidationError

    from analytics import AnalyticsResult

    report = build_report(load_experiment_artifacts(evidence / "experiment"))
    data = report.model_dump(mode="json")
    if mutation == "false_approvals":
        data["human_impact"]["false_approval"] = 999
    elif mutation == "confirmed_pairs":
        data["search_comparison"]["methods"]["random"]["confirmed_pairs"] = 999
    elif mutation == "matrix_rate":
        next(c for c in data["fragility_matrix"] if c["valid"])["error_rate"] = 0.9
    elif mutation == "physical_requests":
        data["execution_accounting"]["physical_model_requests"] += 1
        data["experiment_overview"]["physical_model_requests"] += 1
    elif mutation == "matched":
        data["search_comparison"]["matched_counts"]["both"] = 999
    elif mutation == "protocol_counts":
        data["search_comparison"]["methods"]["random"]["completed_protocols"] = 999
        data["search_comparison"]["methods"]["genetic"]["completed_protocols"] = -997
    else:
        data["execution_accounting"]["known_token_usage"] = {"input_tokens": 999}
        data["experiment_overview"]["known_token_usage"] = {"input_tokens": 999}
    with pytest.raises(ValidationError):
        AnalyticsResult.model_validate(data)
    path = tmp_path / f"{mutation}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_analytics(path)


def test_reduction_and_mitigation_nested_totals_are_validated(evidence):
    import copy

    from pydantic import ValidationError

    from analytics import AnalyticsResult

    report = build_report(
        load_experiment_artifacts(evidence / "experiment"),
        reductions=[load_reduction(evidence / "reduction.json")],
        mitigations=[load_mitigation(evidence / "mitigation.json")],
    )
    original = report.model_dump(mode="json")
    for kind in ("reduction", "mitigation", "reduction_fault", "multi_fault"):
        data = copy.deepcopy(original)
        if kind == "reduction":
            data["reductions"][0]["reduction_percentage"] = 99
        elif kind == "mitigation":
            data["mitigations"][0]["counts"]["guarded"]["wrong"] = 999
        elif kind == "reduction_fault":
            data["reductions"][0]["best_schedule"]["faults"][0]["parameters"][
                "replacement_version"
            ] = "v99"
        else:
            data["multi_fault"][0]["faults"][0]["field"] = "/altered"
        with pytest.raises(ValidationError):
            AnalyticsResult.model_validate(data)


def test_referenced_source_rejects_coherent_but_false_accounting(evidence):
    report = build_report(
        load_experiment_artifacts(evidence / "experiment"),
        references={"experiment": "experiment"},
    )
    data = report.model_dump(mode="json")
    data["execution_accounting"]["elapsed_ms"] += 1
    data["experiment_overview"]["elapsed_ms"] += 1
    path = evidence / "tampered-analytics.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="experiment"):
        load_analytics(path)


def test_referenced_bundle_rejects_falsified_execution_source(evidence):
    bundle = load_bundle(evidence / "bundles" / "guarded-001.json")
    report = build_report(
        load_experiment_artifacts(evidence / "experiment"),
        bundles=[bundle],
        references={"experiment": "experiment", "bundle:0": "bundles/guarded-001.json"},
    )
    data = report.model_dump(mode="json")
    data["evidence"][0]["execution_source"] = "live"
    path = evidence / "wrong-source-analytics.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="playback"):
        load_analytics(path)


def test_offline_cli_without_credentials(evidence, tmp_path, monkeypatch):
    import subprocess
    import sys

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = tmp_path / "report.json"
    csv_path = tmp_path / "matrix.csv"
    command = [
        sys.executable,
        "-m",
        "analytics.cli",
        "--experiment",
        str(evidence / "experiment"),
        "--mitigation",
        str(evidence / "mitigation.json"),
        "--execution-source",
        "scripted",
        "--output",
        str(output),
        "--csv",
        str(csv_path),
    ]
    process = subprocess.run(command, capture_output=True, text=True, check=False)
    assert process.returncode == 0, process.stderr
    result = load_analytics(output)
    assert result.experiment_overview["execution_source"] == "scripted"
    assert result.mitigations[0]["execution_source"] == "scripted"
    assert any("no portable reference" in warning for warning in result.warnings)
    assert (
        subprocess.run(command, capture_output=True, text=True, check=False).returncode
        != 0
    )


def test_reduction_and_confirmation_validation(evidence, tmp_path):
    data = json.loads((evidence / "reduction.json").read_text(encoding="utf-8"))
    confirmation = tmp_path / "confirmation.json"
    confirmation.write_text(json.dumps(data["original_confirmation"]), encoding="utf-8")
    assert load_confirmation(confirmation).status == "reproduced"
    data["deletion_checks"] = []
    altered = tmp_path / "altered.json"
    altered.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="1-minimality"):
        load_reduction(altered)


def test_partial_experiment(evidence, tmp_path):
    cfg = make_config(
        experiment_id="partial",
        profile="custom",
        case_ids=("S03",),
        model_identity=ScriptedModel.model,
        output_directory=str(tmp_path / "partial"),
        execution_source="scripted",
        method_request_ceiling=30,
        global_request_budget=5,
        candidate_budget=2,
        screening_repeats=3,
    )
    run_experiment(cfg, ScriptedModel())
    report = build_report(load_experiment_artifacts(tmp_path / "partial"))
    assert report.experiment_overview["status"] == "partial"
    assert report.experiment_overview["excluded_cases"]
    assert report.search_comparison["methods"]["random"]["confirmed_rate"] is None
    assert all(c.error_rate is None for c in report.fragility_matrix)


def test_false_approval_is_separate_from_false_rejection(evidence, tmp_path):
    from experiments.engine import SearchRecord
    from runner import start_persistent
    from search.random_search import (
        CandidateResult,
        evaluate_candidate,
        schedule_signature,
    )

    case = next(c for c in load_cases("heldout") if c.case_id == "S06")
    evaluation = next(e for e in load_evaluations("heldout") if e.case_id == "S06")
    adapter = ScriptedModel()
    db = tmp_path / "case.sqlite"
    source = start_persistent(case, adapter, ExecutionConfig(), db)
    fault = Fault(
        fault_id="income",
        target_tool="read_application",
        call_number=1,
        field="/annual_income",
        operation="value_corruption",
        parameters={"replacement": 250000},
        seed=7,
    )
    schedule = FaultSchedule(faults=[fault])
    checkpoint, comparison = evaluate_candidate(
        case, source, adapter, evaluation, db, schedule
    )
    candidate = CandidateResult(
        signature=schedule_signature(schedule),
        schedule=schedule,
        source_checkpoint_id=checkpoint,
        classification=comparison.decision_comparison,
        comparison=comparison,
    )
    exp = load_experiment_artifacts(evidence / "experiment").model_copy(deep=True)
    exp.config = make_config(
        experiment_id="approval",
        profile="custom",
        case_ids=("S06",),
        model_identity=adapter.model,
        output_directory=str(tmp_path / "unused"),
        execution_source="scripted",
        method_request_ceiling=50,
        global_request_budget=100,
        candidate_budget=1,
        screening_repeats=1,
    )
    exp.screening = []
    exp.accounting = {}
    exp.searches = [
        SearchRecord(
            case_id="S06",
            seed=7,
            method="random",
            status="incomplete",
            candidate_evaluations=1,
            result={"candidates": [candidate.model_dump(mode="json")]},
        )
    ]
    impact = build_report(exp).human_impact
    assert impact["false_approval"] == 1
    assert impact.get("false_rejection", 0) == 0


def test_technical_fault_is_not_counted_as_decision_error(evidence, tmp_path):
    from experiments.engine import SearchRecord
    from runner import start_persistent
    from search.random_search import (
        CandidateResult,
        evaluate_candidate,
        schedule_signature,
    )

    case = next(c for c in load_cases("heldout") if c.case_id == "S03")
    evaluation = next(e for e in load_evaluations("heldout") if e.case_id == "S03")
    original_income = case.synthetic_inputs["application"]["annual_income"]

    class Failing(ScriptedModel):
        def request(self, messages, timeout_seconds):
            if any(
                m.get("name") == "read_application"
                and m.get("result", {}).get("annual_income") != original_income
                for m in messages
                if m.get("role") == "tool"
            ):
                raise RuntimeError("scripted technical failure")
            return super().request(messages, timeout_seconds)

    adapter = Failing()
    db = tmp_path / "technical.sqlite"
    source = start_persistent(case, adapter, ExecutionConfig(), db)
    fault = Fault(
        fault_id="income",
        target_tool="read_application",
        call_number=1,
        field="/annual_income",
        operation="value_corruption",
        parameters={"replacement": original_income + 1},
        seed=7,
    )
    schedule = FaultSchedule(faults=[fault])
    checkpoint, comparison = evaluate_candidate(
        case, source, adapter, evaluation, db, schedule
    )
    candidate = CandidateResult(
        signature=schedule_signature(schedule),
        schedule=schedule,
        source_checkpoint_id=checkpoint,
        classification=comparison.decision_comparison,
        comparison=comparison,
    )
    exp = load_experiment_artifacts(evidence / "experiment").model_copy(deep=True)
    exp.screening = []
    exp.accounting = {}
    exp.searches = [
        SearchRecord(
            case_id="S03",
            seed=7,
            method="random",
            status="incomplete",
            candidate_evaluations=1,
            result={"candidates": [candidate.model_dump(mode="json")]},
        )
    ]
    report = build_report(exp)
    cell = next(
        c
        for c in report.fragility_matrix
        if c.tool == "read_application" and c.operation == "value_corruption"
    )
    assert (
        cell.status,
        cell.applied,
        cell.valid,
        cell.technical_failures,
        cell.error_rate,
    ) == ("attempted_invalid", 1, 0, 1, None)
    assert report.human_impact["technical_failure"] == 1


def test_dashboard_recorded_views(evidence, tmp_path):
    from streamlit.testing.v1 import AppTest

    report = build_report(
        load_experiment_artifacts(evidence / "experiment"),
        reductions=[load_reduction(evidence / "reduction.json")],
        mitigations=[load_mitigation(evidence / "mitigation.json")],
    )
    save_analytics(report, tmp_path / "analytics.json")
    shutil.copytree(evidence / "bundles", tmp_path / "mitigation/bundles")
    app = AppTest.from_string(
        "from pathlib import Path\nfrom dashboard.app import main\n"
        f"main(Path({str(tmp_path)!r}))"
    ).run(timeout=30)
    for view in app.radio[0].options[1:]:
        app.radio[0].set_value(view).run(timeout=30)
        assert not app.exception and not app.error, view
        assert app.table or app.dataframe or app.selectbox, view
