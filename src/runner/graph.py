import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contracts import Case, Checkpoint, ExecutionTrace, Outcome
from runtime.mock import MockTools
from runtime.model import (
    ExecutionConfig,
    ModelAdapter,
    ModelResponse,
    ToolRequest,
    TransientModelError,
)


class AgentState(TypedDict):
    schema_version: int
    case_id: str
    fixture_version: str
    fixture_hash: str
    run_id: str
    model_identity: str | None
    question: str
    config: dict
    messages: list
    tool_request: dict | None
    pending_result: JsonValue
    has_pending: bool
    tool_counts: dict
    model_calls: int
    tool_calls: int
    token_usage: dict
    usage_missing_requests: int
    checkpoints: list
    final: dict | None
    error: str | None
    provider_error: dict | None
    termination: str | None
    active_ms: float


class _SavedState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: int
    case_id: str
    fixture_version: str
    fixture_hash: str
    run_id: str
    model_identity: str | None
    question: str
    config: dict[str, JsonValue]
    messages: list[dict[str, JsonValue]]
    tool_request: dict[str, JsonValue] | None
    pending_result: JsonValue
    has_pending: bool
    tool_counts: dict[str, int]
    model_calls: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    token_usage: dict[str, int]
    usage_missing_requests: int = Field(ge=0)
    checkpoints: list[dict[str, JsonValue]]
    final: dict[str, JsonValue] | None
    error: str | None
    provider_error: dict[str, JsonValue] | None = None
    termination: str | None
    active_ms: float = Field(ge=0)


def _fingerprint(case: Case) -> str:
    data = json.dumps(
        case.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _initial(case: Case, config: ExecutionConfig, adapter: ModelAdapter) -> AgentState:
    return {
        "schema_version": 1,
        "case_id": case.case_id,
        "fixture_version": case.fixture_version,
        "fixture_hash": _fingerprint(case),
        "run_id": str(uuid4()),
        "model_identity": getattr(adapter, "model", None),
        "question": case.question,
        "config": config.model_dump(mode="json"),
        "messages": [{"role": "user", "content": case.question}],
        "tool_request": None,
        "pending_result": None,
        "has_pending": False,
        "tool_counts": {},
        "model_calls": 0,
        "tool_calls": 0,
        "token_usage": {},
        "usage_missing_requests": 0,
        "checkpoints": [],
        "final": None,
        "error": None,
        "provider_error": None,
        "termination": None,
        "active_ms": 0.0,
    }


def _validate(state: dict, case: Case, thread_id: str) -> AgentState:
    saved = _SavedState.model_validate(state)
    if saved.schema_version != 1 or saved.run_id != thread_id:
        raise ValueError("incompatible persisted execution identity")
    if (
        saved.case_id != case.case_id
        or saved.fixture_version != case.fixture_version
        or saved.fixture_hash != _fingerprint(case)
    ):
        raise ValueError("persisted execution does not match case or fixture version")
    config = ExecutionConfig.model_validate(saved.config)
    if (
        saved.model_calls > config.max_model_calls
        or saved.tool_calls > config.max_tool_calls
    ):
        raise ValueError("persisted execution exceeds configured budgets")
    previous = None
    for checkpoint in saved.checkpoints:
        parsed = Checkpoint.model_validate(checkpoint)
        if parsed.run_id != thread_id or parsed.parent_checkpoint_id != previous:
            raise ValueError("invalid checkpoint lineage")
        previous = parsed.checkpoint_id
    if any(
        value < 0
        for value in (*saved.tool_counts.values(), *saved.token_usage.values())
    ):
        raise ValueError("negative persisted counters")
    if sum(saved.tool_counts.values()) != saved.tool_calls:
        raise ValueError("tool counters disagree")
    if saved.usage_missing_requests > saved.model_calls:
        raise ValueError("usage count exceeds model calls")
    if saved.has_pending:
        if not saved.tool_request or not saved.checkpoints or not saved.messages:
            raise ValueError("invalid pending tool state")
        request = ToolRequest.model_validate(saved.tool_request)
        latest = Checkpoint.model_validate(saved.checkpoints[-1])
        if (
            latest.tool_name != request.name
            or latest.pending_result != saved.pending_result
            or latest.call_number != saved.tool_counts.get(request.name)
            or saved.messages[-1] != {"role": "assistant", "tool": saved.tool_request}
        ):
            raise ValueError("pending tool state does not match checkpoint")
    return saved.model_dump()


def _build(adapter: ModelAdapter, tools, checkpointer=None):
    def model_node(s: AgentState):
        started = perf_counter()
        cfg = ExecutionConfig.model_validate(s["config"])
        calls = s["model_calls"]
        usage = dict(s["token_usage"])
        missing = s["usage_missing_requests"]
        update = {}
        for attempt in range(cfg.max_retries + 1):
            if calls >= cfg.max_model_calls:
                update = {"error": "ModelCallLimit", "termination": "budget"}
                break
            calls += 1
            response = None
            try:
                response = adapter.request(deepcopy(s["messages"]), cfg.timeout_seconds)
                reported = response.usage
                response = ModelResponse.model_validate(response.model_dump())
            except Exception as exc:  # noqa: BLE001
                reported = getattr(exc, "usage", None)
                if reported is None and response is not None:
                    reported = getattr(response, "usage", None)
                if reported is None:
                    missing += 1
                else:
                    for key, value in reported.items():
                        usage[key] = usage.get(key, 0) + value
                if isinstance(exc, TransientModelError) and attempt < cfg.max_retries:
                    continue
                update = {
                    "error": getattr(exc, "error_type", type(exc).__name__),
                    "provider_error": getattr(exc, "provider_error", None),
                    "termination": "error",
                }
                break
            if reported is None:
                missing += 1
            else:
                for key, value in reported.items():
                    usage[key] = usage.get(key, 0) + value
            if response.final:
                if response.final.decision != "review" and not {
                    "read_application",
                    "get_policy_index",
                    "get_policy_version",
                }.issubset(s["tool_counts"]):
                    update = {
                        "error": "MissingRequiredToolCalls",
                        "termination": "error",
                    }
                else:
                    update = {
                        "final": response.final.model_dump(mode="json"),
                        "termination": "success",
                    }
            else:
                update = {"tool_request": response.tool.model_dump(mode="json")}
            break
        return {
            **update,
            "model_calls": calls,
            "token_usage": usage,
            "usage_missing_requests": missing,
            "active_ms": s["active_ms"] + (perf_counter() - started) * 1000,
        }

    def tool_node(s: AgentState):
        started = perf_counter()
        cfg = ExecutionConfig.model_validate(s["config"])
        if s["tool_calls"] >= cfg.max_tool_calls:
            return {"error": "ToolCallLimit", "termination": "budget"}
        request = s["tool_request"]
        name = request["name"]
        history = deepcopy(s["messages"])
        history.append({"role": "assistant", "tool": deepcopy(request)})
        counts = dict(s["tool_counts"])
        counts[name] = counts.get(name, 0) + 1
        tool_calls = s["tool_calls"] + 1
        update = {"messages": history, "tool_counts": counts, "tool_calls": tool_calls}
        try:
            result = getattr(tools, name)(**request["arguments"])
            checkpoint = Checkpoint(
                checkpoint_id=str(uuid4()),
                run_id=s["run_id"],
                parent_checkpoint_id=s["checkpoints"][-1]["checkpoint_id"]
                if s["checkpoints"]
                else None,
                message_history=history,
                tool_name=name,
                call_number=counts[name],
                pending_result=deepcopy(result),
                local_snapshot={
                    "tool_counts": counts,
                    "model_calls": s["model_calls"],
                    "tool_calls": tool_calls,
                },
            )
            update.update(
                {
                    "pending_result": deepcopy(result),
                    "has_pending": True,
                    "checkpoints": [
                        *s["checkpoints"],
                        checkpoint.model_dump(mode="json"),
                    ],
                }
            )
        except Exception as exc:  # noqa: BLE001
            update.update({"error": type(exc).__name__, "termination": "error"})
        update["active_ms"] = s["active_ms"] + (perf_counter() - started) * 1000
        return update

    def deliver_node(s: AgentState):
        messages = deepcopy(s["messages"])
        messages.append(
            {
                "role": "tool",
                "name": s["tool_request"]["name"],
                "result": deepcopy(s["pending_result"]),
            }
        )
        return {
            "messages": messages,
            "pending_result": None,
            "has_pending": False,
            "tool_request": None,
        }

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tool", tool_node)
    graph.add_node("deliver", deliver_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: END if s["termination"] else "tool")
    graph.add_conditional_edges(
        "tool", lambda s: END if s["termination"] else "deliver"
    )
    graph.add_edge("deliver", "model")
    return graph.compile(checkpointer=checkpointer)


def _trace(s: AgentState, *, paused: bool = False) -> ExecutionTrace:
    outcome = None
    if not paused:
        if s["final"] is not None:
            outcome = Outcome(
                **s["final"], model_calls=s["model_calls"], latency_ms=s["active_ms"]
            )
        else:
            outcome = Outcome(
                error_type=s["error"] or "ExecutionError",
                model_calls=s["model_calls"],
                latency_ms=s["active_ms"],
            )
    metadata = {
        "fixture_version": s["fixture_version"],
        "termination": "paused" if paused else s["termination"],
        "tool_calls": s["tool_calls"],
        "message_history": deepcopy(s["messages"]),
        "usage_missing_requests": s["usage_missing_requests"],
    }
    if s["token_usage"]:
        metadata["token_usage"] = dict(s["token_usage"])
    if s.get("provider_error") is not None:
        metadata["provider_error"] = deepcopy(s["provider_error"])
    return ExecutionTrace(
        run_id=s["run_id"],
        case_id=s["case_id"],
        checkpoints=deepcopy(s["checkpoints"]),
        outcome=outcome,
        metadata=metadata,
    )


def _settings(state: AgentState) -> dict:
    cfg = ExecutionConfig.model_validate(state["config"])
    return {
        "configurable": {"thread_id": state["run_id"]},
        "recursion_limit": 4 * (cfg.max_model_calls + cfg.max_tool_calls + 1),
    }


def run_agent(
    case: Case, adapter: ModelAdapter, config: ExecutionConfig, *, tools=None
) -> ExecutionTrace:
    state = _initial(case, config, adapter)
    graph = _build(adapter, tools if tools is not None else MockTools(case))
    result = graph.invoke(state, config=_settings(state))
    return _trace(result)


def start_persistent(
    case: Case,
    adapter: ModelAdapter,
    config: ExecutionConfig,
    database: str | Path,
    *,
    pause_before_delivery: bool = False,
    tools=None,
) -> ExecutionTrace:
    state = _initial(case, config, adapter)
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(adapter, tools if tools is not None else MockTools(case), saver)
        result = graph.invoke(
            state,
            config=_settings(state),
            interrupt_before=["deliver"] if pause_before_delivery else None,
            durability="sync",
        )
        snapshot = graph.get_state(_settings(state))
        checked = _validate(result, case, state["run_id"])
        return _trace(checked, paused=snapshot.next == ("deliver",))


def load_persistent(case: Case, database: str | Path, thread_id: str) -> dict:
    if not Path(database).is_file():
        raise FileNotFoundError(f"checkpoint database does not exist: {database}")
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(None, None, saver)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.values:
            raise ValueError("execution thread not found")
        state = _validate(snapshot.values, case, thread_id)
        return deepcopy(state)


def resume_persistent(
    case: Case,
    adapter: ModelAdapter,
    database: str | Path,
    thread_id: str,
    *,
    pause_before_delivery: bool = False,
    tools=None,
) -> ExecutionTrace:
    if not Path(database).is_file():
        raise FileNotFoundError(f"checkpoint database does not exist: {database}")
    with SqliteSaver.from_conn_string(str(database)) as saver:
        graph = _build(adapter, tools if tools is not None else MockTools(case), saver)
        key = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(key)
        if not snapshot.values:
            raise ValueError("execution thread not found")
        state = _validate(snapshot.values, case, thread_id)
        if (
            snapshot.next != ("deliver",)
            or not state["has_pending"]
            or state["termination"] is not None
        ):
            raise ValueError("execution is not paused before tool-result delivery")
        if (
            state["model_identity"] is not None
            and getattr(adapter, "model", None) != state["model_identity"]
        ):
            raise ValueError("resume model does not match original execution")
        result = graph.invoke(
            None,
            config=_settings(state),
            interrupt_before=["deliver"] if pause_before_delivery else None,
            durability="sync",
        )
        after = graph.get_state(key)
        checked = _validate(result, case, thread_id)
        return _trace(checked, paused=after.next == ("deliver",))
