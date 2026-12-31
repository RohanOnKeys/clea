import json

import pytest
from pydantic import ValidationError

from contracts import Decision
from fixture_loading import load_cases, load_evaluations
from replay import (
    EvidenceBundle,
    ReplayConfig,
    export_bundle,
    fresh_replay,
    load_bundle,
    playback,
    save_bundle,
)
from runner import create_branch, resume_persistent, start_persistent
from runner.branching import FaultSchedule
from runtime.mock import MockTools
from runtime.model import ExecutionConfig
from tests.integration.test_branching import EvidenceAgent, make_fault


def make_evidence(tmp_path, *, null_value=False):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "source.sqlite"

    class Tools(MockTools):
        def read_application(self):
            result = super().read_application()
            if null_value:
                result["extra"] = None
            return result

    source = start_persistent(
        case,
        EvidenceAgent(),
        ExecutionConfig(),
        database,
        pause_before_delivery=True,
        tools=Tools(case),
    )
    fault = (
        make_fault("remove-null", "read_application", "/extra", "missing_field")
        if null_value
        else make_fault(
            "income",
            "read_application",
            "/annual_income",
            "value_corruption",
            {"replacement": 260000},
        )
    )
    schedule = FaultSchedule(faults=[fault])
    cp = source.checkpoints[-1].checkpoint_id
    clean = create_branch(case, EvidenceAgent(), database, source.run_id, cp)
    faulted = create_branch(
        case, EvidenceAgent(), database, source.run_id, cp, schedule
    )
    clean = resume_persistent(case, EvidenceAgent(), database, clean.run_id)
    faulted = resume_persistent(case, EvidenceAgent(), database, faulted.run_id)
    bundle = export_bundle(
        case,
        evaluation,
        database,
        source.run_id,
        cp,
        clean,
        faulted,
        execution_source="scripted",
    )
    return bundle, database


def test_portable_playback_and_fresh_replay(tmp_path, monkeypatch):
    import importlib

    from runtime.model import OpenAIModel

    bundle, database = make_evidence(tmp_path)
    original = bundle.model_dump_json()
    separate = tmp_path / "separate"
    separate.mkdir()
    file = separate / "bundle.json"
    save_bundle(bundle, file)
    with pytest.raises(FileExistsError):
        save_bundle(bundle, file)
    database.unlink()
    module = importlib.import_module("replay.bundle")
    monkeypatch.setattr(
        module, "load_cases", lambda *_: pytest.fail("loaded fixture library")
    )
    monkeypatch.setattr(
        module, "load_evaluations", lambda *_: pytest.fail("loaded evaluation library")
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        OpenAIModel, "from_env", lambda: pytest.fail("playback called a model")
    )
    loaded = load_bundle(file)
    one, two = playback(loaded), playback(loaded)
    assert one == two and one.validation["comparison_recomputed"]
    assert one.faulted["fault_audit"][0]["original_result"]["annual_income"] == 240000
    assert one.faulted["fault_audit"][0]["delivered_result"]["annual_income"] == 260000
    agent = EvidenceAgent()
    result = fresh_replay(
        loaded,
        agent,
        ReplayConfig(execution_limits=ExecutionConfig()),
        separate / "replay",
    )
    assert result.comparison.classification == "matching_recorded_decision_behavior"
    assert result.clean_trace.run_id != result.faulted_trace.run_id
    assert result.clean_trace.run_id != loaded.payload.clean_trace.run_id
    assert result.clean_trace.parent_run_id == loaded.payload.source_run_id
    assert result.new_model_requests == len(agent.histories) == 6
    assert result.historical_prefix_model_calls == 1
    assert agent.histories[3][-1]["result"]["annual_income"] == 260000
    assert original == bundle.model_dump_json()
    assert "expected_clean_decision" not in str(agent.histories)
    another = fresh_replay(
        loaded,
        EvidenceAgent(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        separate / "replay2",
    )
    assert another.clean_trace.run_id != result.clean_trace.run_id
    assert another.faulted_trace.run_id != result.faulted_trace.run_id
    with pytest.raises(FileExistsError):
        fresh_replay(
            loaded,
            EvidenceAgent(),
            ReplayConfig(execution_limits=ExecutionConfig()),
            separate / "replay",
        )


def test_divergent_decision_and_citation(tmp_path):
    bundle, _ = make_evidence(tmp_path)

    class Divergent(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final and response.final.decision == Decision.REJECT:
                response.final.decision = Decision.APPROVE
            return response

    result = fresh_replay(
        bundle,
        Divergent(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "divergent",
    )
    assert result.comparison.classification == "divergent_decision_behavior"

    class Citation(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            response = super().request(messages, timeout_seconds)
            if response.final:
                response.final.cited_policy = "v1"
            return response

    result = fresh_replay(
        bundle,
        Citation(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "citation",
    )
    assert result.comparison.classification == "divergent_citation_or_tool_behavior"


def test_tool_sequence_divergence(tmp_path):
    from runtime.model import ModelResponse

    bundle, _ = make_evidence(tmp_path)

    class ExtraLookup(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            count = sum(
                m.get("role") == "tool" and m.get("name") == "get_policy_index"
                for m in messages
            )
            if count == 1:
                return ModelResponse.model_validate(
                    {"tool": {"name": "get_policy_index", "arguments": {}}}
                )
            return super().request(messages, timeout_seconds)

    result = fresh_replay(
        bundle,
        ExtraLookup(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "extra",
    )
    assert result.comparison.decisions_match
    assert not result.comparison.tool_sequences_match
    assert result.comparison.classification == "divergent_citation_or_tool_behavior"


def test_replay_technical_and_budget(tmp_path):
    bundle, _ = make_evidence(tmp_path)

    class Broken(EvidenceAgent):
        def request(self, messages, timeout_seconds):
            raise RuntimeError("offline")

    failed = fresh_replay(
        bundle,
        Broken(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "failure",
    )
    assert failed.comparison.classification == "technical_failure"
    limited = fresh_replay(
        bundle,
        EvidenceAgent(),
        ReplayConfig(execution_limits=ExecutionConfig(), total_model_request_budget=1),
        tmp_path / "budget",
    )
    assert limited.new_model_requests == 1
    assert limited.comparison.classification == "incomplete_replay"


def test_incompatible_config_and_model(tmp_path):
    bundle, _ = make_evidence(tmp_path)
    adapter = EvidenceAgent()
    adapter.model = "different"
    with pytest.raises(ValueError, match="model identity"):
        fresh_replay(
            bundle,
            adapter,
            ReplayConfig(execution_limits=ExecutionConfig()),
            tmp_path / "wrong",
        )
    with pytest.raises(ValueError, match="settings"):
        fresh_replay(
            bundle,
            EvidenceAgent(),
            ReplayConfig(execution_limits=ExecutionConfig(max_model_calls=2)),
            tmp_path / "limits",
        )
    assert not (tmp_path / "wrong").exists()
    wrong_case = bundle.payload.case.model_copy(deep=True)
    wrong_case.question = "different"
    file = tmp_path / "bundle.json"
    save_bundle(bundle, file)
    with pytest.raises(ValueError, match="fixture"):
        load_bundle(file, expected_case=wrong_case)
    with pytest.raises(ValueError, match="fixture"):
        fresh_replay(
            bundle,
            EvidenceAgent(),
            ReplayConfig(execution_limits=ExecutionConfig()),
            tmp_path / "fixture",
            expected_case=wrong_case,
        )


def test_export_excludes_unrelated_threads(tmp_path):
    bundle, database = make_evidence(tmp_path)
    unrelated = start_persistent(
        load_cases("development")[1], EvidenceAgent(), ExecutionConfig(), database
    )
    payload = bundle.payload
    exported = export_bundle(
        payload.case,
        payload.evaluation,
        database,
        payload.source_run_id,
        payload.source_checkpoint_id,
        payload.clean_trace,
        payload.faulted_trace,
        execution_source="scripted",
    )
    assert unrelated.run_id not in exported.model_dump_json()


def test_integrity_schema_fixture_and_secrets(tmp_path, monkeypatch):
    bundle, _ = make_evidence(tmp_path)
    data = json.loads(bundle.model_dump_json())
    data["sha256"] = "0" * 64
    with pytest.raises(ValidationError, match="integrity"):
        EvidenceBundle.model_validate(data)
    data = json.loads(bundle.model_dump_json())
    data["payload"]["schema_version"] = "99"
    with pytest.raises(ValidationError):
        EvidenceBundle.model_validate(data)
    data = json.loads(bundle.model_dump_json())
    del data["payload"]["schema_version"]
    with pytest.raises(ValidationError):
        EvidenceBundle.model_validate(data)
    data = json.loads(bundle.model_dump_json())
    data["payload"]["fixture_fingerprint"] = "wrong"
    import hashlib

    from replay.bundle import _canonical_data

    data["sha256"] = hashlib.sha256(_canonical_data(data["payload"])).hexdigest()
    with pytest.raises(ValidationError, match="fingerprint"):
        EvidenceBundle.model_validate(data)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-test-abcdef")
    bundle.payload.metadata["unsafe"] = "sk-secret-test-abcdef"
    with pytest.raises(ValidationError):
        save_bundle(bundle, tmp_path / "unsafe.json")


def test_missing_and_explicit_null_are_preserved(tmp_path):
    bundle, _ = make_evidence(tmp_path, null_value=True)
    record = bundle.payload.faulted_trace.applied_faults[0]
    assert "before_value" in record.model_fields_set and record.before_value is None
    assert "after_value" not in record.model_fields_set
    file = tmp_path / "bundle.json"
    save_bundle(bundle, file)
    record = load_bundle(file).payload.faulted_trace.applied_faults[0]
    assert (
        "before_value" in record.model_fields_set
        and "after_value" not in record.model_fields_set
    )


def test_recorded_fault_audit_tampering_rejected(tmp_path):
    bundle, _ = make_evidence(tmp_path)
    payload = bundle.payload.model_copy(deep=True)
    payload.faulted_trace.metadata["fault_audit"][0]["delivered_result"][
        "annual_income"
    ] = 1
    with pytest.raises(ValidationError, match="audit"):
        type(payload).model_validate_json(payload.model_dump_json())
    payload = bundle.payload.model_copy(deep=True)
    payload.faulted_trace.metadata["message_history"][0]["content"] = "changed"
    with pytest.raises(ValidationError, match="history"):
        type(payload).model_validate_json(payload.model_dump_json())


def test_optional_confirmation_and_reduction(tmp_path):
    from search import (
        ConfirmationConfig,
        ConfirmationEvaluator,
        ReductionConfig,
        reduce_faults,
    )

    bundle, _ = make_evidence(tmp_path)
    payload = bundle.payload
    evaluator = ConfirmationEvaluator(
        payload.case,
        EvidenceAgent(),
        payload.evaluation,
        tmp_path / "confirmation.sqlite",
        ConfirmationConfig(),
    )
    reduction = reduce_faults(
        payload.original_schedule, Decision.REJECT, evaluator, ReductionConfig()
    )
    bundle = export_bundle(
        payload.case,
        payload.evaluation,
        tmp_path / "source.sqlite",
        payload.source_run_id,
        payload.source_checkpoint_id,
        payload.clean_trace,
        payload.faulted_trace,
        execution_source="scripted",
        reduced_schedule=reduction.best_schedule,
        confirmation=reduction.original_confirmation,
        reduction=reduction,
    )
    path = tmp_path / "with-history.json"
    save_bundle(bundle, path)
    view = playback(load_bundle(path))
    assert view.confirmation["status"] == "reproduced"
    assert view.reduction["classification"] == "original_already_1_minimal"
    assert len(view.confirmation["trials"]) == 3


def test_legacy_nested_confirmation_checksum_before_defaults(tmp_path, monkeypatch):
    import hashlib

    from replay.bundle import _canonical_data
    from search import ConfirmationConfig, ConfirmationEvaluator

    assert "safeguard" in ExecutionConfig().model_dump(mode="json")

    bundle, _ = make_evidence(tmp_path)
    payload = bundle.payload
    evaluator = ConfirmationEvaluator(
        payload.case,
        EvidenceAgent(),
        payload.evaluation,
        tmp_path / "legacy-confirmation.sqlite",
        ConfirmationConfig(),
    )
    confirmation = evaluator.confirm(payload.original_schedule, Decision.REJECT)
    bundle = export_bundle(
        payload.case,
        payload.evaluation,
        tmp_path / "source.sqlite",
        payload.source_run_id,
        payload.source_checkpoint_id,
        payload.clean_trace,
        payload.faulted_trace,
        execution_source="scripted",
        confirmation=confirmation,
    )
    current = json.loads(bundle.model_dump_json())
    legacy = json.loads(bundle.model_dump_json())
    legacy["payload"]["confirmation"]["execution_limits"].pop("safeguard", None)
    legacy["sha256"] = hashlib.sha256(_canonical_data(legacy["payload"])).hexdigest()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    legacy_path = tmp_path / "legacy-nested.json"
    legacy_path.write_text(json.dumps(legacy), encoding="utf-8")
    restored = load_bundle(legacy_path)
    assert playback(restored).confirmation["status"] == "reproduced"
    assert (
        "safeguard"
        not in json.loads(restored.model_dump_json())["payload"]["confirmation"][
            "execution_limits"
        ]
    )
    assert EvidenceBundle.model_validate(current) == bundle
    for data in (legacy, current):
        data["payload"]["case"]["question"] = "tampered"
        with pytest.raises(ValidationError, match="integrity"):
            EvidenceBundle.model_validate(data)


@pytest.mark.parametrize("unreached", [False, True])
def test_invalid_and_unreached_faults_are_preserved(tmp_path, unreached):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    db = tmp_path / "source.sqlite"
    source = start_persistent(
        case, EvidenceAgent(), ExecutionConfig(), db, pause_before_delivery=True
    )
    cp = source.checkpoints[-1].checkpoint_id
    fault = (
        make_fault(
            "later", "read_application", "/annual_income", "missing_field", call=2
        )
        if unreached
        else make_fault(
            "noop",
            "read_application",
            "/annual_income",
            "value_corruption",
            {"replacement": 240000},
        )
    )
    clean = create_branch(case, EvidenceAgent(), db, source.run_id, cp)
    faulty = create_branch(
        case, EvidenceAgent(), db, source.run_id, cp, FaultSchedule(faults=[fault])
    )
    clean = resume_persistent(case, EvidenceAgent(), db, clean.run_id)
    faulty = resume_persistent(case, EvidenceAgent(), db, faulty.run_id)
    bundle = export_bundle(
        case,
        evaluation,
        db,
        source.run_id,
        cp,
        clean,
        faulty,
        execution_source="scripted",
    )
    view = playback(bundle)
    assert not view.faulted["applied_faults"][0]["applied"]
    assert view.faulted["applied_faults"][0]["failure_reason"]
    result = fresh_replay(
        bundle,
        EvidenceAgent(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "fresh",
    )
    assert result.comparison.classification == "invalid_fault_application"


def test_cli_operations_offline(tmp_path, monkeypatch, capsys):
    from replay.cli import main
    from runner.serialization import save_trace
    from runtime.model import OpenAIModel

    bundle, database = make_evidence(tmp_path)
    clean = tmp_path / "clean.json"
    faulty = tmp_path / "faulty.json"
    output = tmp_path / "evidence.json"
    save_trace(bundle.payload.clean_trace, clean)
    save_trace(bundle.payload.faulted_trace, faulty)
    monkeypatch.setattr(
        "sys.argv",
        [
            "replay",
            "export",
            "--case",
            "S01",
            "--database",
            str(database),
            "--source-run",
            bundle.payload.source_run_id,
            "--checkpoint",
            bundle.payload.source_checkpoint_id,
            "--clean-trace",
            str(clean),
            "--faulted-trace",
            str(faulty),
            "--execution-source",
            "scripted",
            "--output",
            str(output),
        ],
    )
    main()
    assert output.is_file()
    monkeypatch.setattr("sys.argv", ["replay", "playback", "--bundle", str(output)])
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    main()
    assert "recorded_comparison" in capsys.readouterr().out
    monkeypatch.setattr(OpenAIModel, "from_env", lambda: EvidenceAgent())
    monkeypatch.setattr(
        "sys.argv",
        [
            "replay",
            "fresh",
            "--bundle",
            str(output),
            "--output-dir",
            str(tmp_path / "fresh"),
            "--model-budget",
            "10",
        ],
    )
    main()
    assert (tmp_path / "fresh" / "replay.json").is_file()
    assert "matching_recorded_decision_behavior" in capsys.readouterr().out


def test_portable_stale_replay_uses_embedded_policy_order(tmp_path, monkeypatch):
    import importlib

    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "source.sqlite"
    source = start_persistent(
        case, EvidenceAgent(), ExecutionConfig(), database, pause_before_delivery=True
    )
    cp = source.checkpoints[0].checkpoint_id
    fault = make_fault(
        "stale",
        "get_policy_index",
        "/current_version",
        "stale_lookup",
        {"replacement_version": "v1"},
    )
    clean = create_branch(case, EvidenceAgent(), database, source.run_id, cp)
    faulted = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        cp,
        FaultSchedule(faults=[fault]),
    )
    clean = resume_persistent(case, EvidenceAgent(), database, clean.run_id)
    faulted = resume_persistent(case, EvidenceAgent(), database, faulted.run_id)
    bundle = export_bundle(
        case,
        evaluation,
        database,
        source.run_id,
        cp,
        clean,
        faulted,
        execution_source="scripted",
    )
    database.unlink()
    module = importlib.import_module("runner.branching")
    monkeypatch.setattr(
        module, "load_policy_context", lambda *_: pytest.fail("external order used")
    )
    result = fresh_replay(
        bundle,
        EvidenceAgent(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "fresh",
    )
    assert result.faulted_trace.outcome.cited_policy == "v1"
    assert result.comparison.classification == "matching_recorded_decision_behavior"


def test_replay_reduced_schedule(tmp_path):
    case = load_cases("development")[0]
    evaluation = load_evaluations("development")[0]
    database = tmp_path / "source.sqlite"
    source = start_persistent(
        case, EvidenceAgent(), ExecutionConfig(), database, pause_before_delivery=True
    )
    cp = source.checkpoints[0].checkpoint_id
    income = make_fault(
        "income",
        "read_application",
        "/annual_income",
        "value_corruption",
        {"replacement": 260000},
    )
    extra = make_fault(
        "order",
        "get_policy_index",
        "/search_results",
        "reordered_search",
        {"permutation": [1, 0]},
    )
    clean = create_branch(case, EvidenceAgent(), database, source.run_id, cp)
    faulty = create_branch(
        case,
        EvidenceAgent(),
        database,
        source.run_id,
        cp,
        FaultSchedule(faults=[income, extra]),
    )
    clean = resume_persistent(case, EvidenceAgent(), database, clean.run_id)
    faulty = resume_persistent(case, EvidenceAgent(), database, faulty.run_id)
    bundle = export_bundle(
        case,
        evaluation,
        database,
        source.run_id,
        cp,
        clean,
        faulty,
        execution_source="scripted",
        reduced_schedule=FaultSchedule(faults=[income]),
    )
    replayed = fresh_replay(
        bundle,
        EvidenceAgent(),
        ReplayConfig(execution_limits=ExecutionConfig()),
        tmp_path / "reduced",
        selected_schedule="reduced",
    )
    assert [f.fault_id for f in replayed.faulted_trace.proposed_faults] == ["income"]
    assert replayed.comparison.classification == "matching_recorded_decision_behavior"
