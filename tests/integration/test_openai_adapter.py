import json
from types import SimpleNamespace

import httpx
import openai

from fixture_loading import load_cases
from runner import start_persistent
from runner.smoke import main
from runtime.model import ExecutionConfig, OpenAIModel


def _adapter(create):
    adapter = OpenAIModel.__new__(OpenAIModel)
    adapter.model = "configured-model"
    adapter.client = SimpleNamespace(
        api_key="private-key-123",
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    return adapter


def _bad_request():
    request = httpx.Request("POST", "https://example.invalid/chat/completions")
    message = (
        "Invalid response_format. Authorization: Bearer header-secret, "
        'api_key="private-key-123", password="hidden value", '
        "secret=other-secret sk-proj-abcdefghi"
    )
    body = {"message": message, "code": "invalid_value", "param": "response_format"}
    response = httpx.Response(400, request=request, json={"error": body})
    return openai.BadRequestError("provider failure", response=response, body=body)


def test_request_format_and_json_instruction():
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            usage=None,
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"final":{"decision":"review","cited_policy":null,"evidence":[]}}'
                    )
                )
            ],
        )

    adapter = _adapter(create)
    result = adapter.request([{"role": "user", "content": "question"}], 12)
    request = calls[0]
    assert request["model"] == "configured-model"
    assert request["timeout"] == 12
    assert request["response_format"] == {"type": "json_object"}
    assert any("json" in item["content"].lower() for item in request["messages"])
    assert request["messages"][0]["role"] == "system"
    assert result.final.decision == "review"


def test_provider_error_is_safe_and_persisted(tmp_path):
    def create(**kwargs):
        raise _bad_request()

    case = load_cases("development")[0]
    trace = start_persistent(
        case, _adapter(create), ExecutionConfig(), tmp_path / "state.sqlite"
    )
    assert trace.outcome.error_type == "BadRequestError"
    assert trace.outcome.model_calls == 1
    details = trace.metadata["provider_error"]
    assert details["http_status"] == 400
    assert details["code"] == "invalid_value"
    assert details["param"] == "response_format"
    assert details["message"].startswith("Invalid response_format.")
    for secret in (
        "private-key-123",
        "header-secret",
        "hidden value",
        "other-secret",
        "sk-proj-abcdefghi",
    ):
        assert secret not in trace.model_dump_json()


def test_smoke_output_includes_sanitized_error(monkeypatch, capsys):
    def create(**kwargs):
        raise _bad_request()

    monkeypatch.setattr(OpenAIModel, "from_env", lambda: _adapter(create))
    monkeypatch.setattr("sys.argv", ["smoke", "--case", "S01"])
    main()
    output = capsys.readouterr().out
    data = json.loads(output)
    assert data["error_type"] == "BadRequestError"
    assert data["provider_error"]["http_status"] == 400
    assert data["provider_error"]["param"] == "response_format"
    assert "private-key-123" not in output
    assert "header-secret" not in output
