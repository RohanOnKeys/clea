from collections import defaultdict
from copy import deepcopy
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from pydantic import JsonValue

from contracts import Case, Checkpoint, ExecutionTrace, Outcome
from runtime.mock import MockTools
from runtime.model import (
    ExecutionConfig,
    ModelAdapter,
    ModelResponse,
    TransientModelError,
)


class AgentState(TypedDict):
    case_id: str
    run_id: str
    question: str
    messages: list[dict[str, JsonValue]]
    tool_request: dict[str, JsonValue] | None
    pending_result: JsonValue
    tool_counts: dict[str, int]
    model_calls: int
    tool_calls: int
    final: dict[str, JsonValue] | None
    error: str | None
    termination: str | None


def run_agent(
    case: Case, adapter: ModelAdapter, config: ExecutionConfig, *, tools=None
) -> ExecutionTrace:
    start = perf_counter()
    trace = ExecutionTrace(
        run_id=str(uuid4()),
        case_id=case.case_id,
        metadata={"fixture_version": case.fixture_version},
    )
    counts: dict[str, int] = defaultdict(int)
    usage: dict[str, int] = defaultdict(int)
    model_calls = 0
    tool_calls = 0
    tools = tools if tools is not None else MockTools(case)
    state: AgentState = {
        "case_id": case.case_id,
        "run_id": trace.run_id,
        "question": case.question,
        "messages": [{"role": "user", "content": case.question}],
        "tool_request": None,
        "pending_result": None,
        "tool_counts": {},
        "model_calls": 0,
        "tool_calls": 0,
        "final": None,
        "error": None,
        "termination": None,
    }

    def model_node(s: AgentState):
        nonlocal model_calls
        if model_calls >= config.max_model_calls:
            return {"error": "ModelCallLimit", "termination": "budget"}
        response = None
        for attempt in range(config.max_retries + 1):
            if model_calls >= config.max_model_calls:
                return {
                    "model_calls": model_calls,
                    "error": "ModelCallLimit",
                    "termination": "budget",
                }
            model_calls += 1
            try:
                response = ModelResponse.model_validate(
                    adapter.request(
                        deepcopy(s["messages"]), config.timeout_seconds
                    ).model_dump()
                )
                break
            except TransientModelError as exc:
                if attempt == config.max_retries:
                    return {
                        "model_calls": model_calls,
                        "error": type(exc).__name__,
                        "termination": "error",
                    }
            except Exception as exc:  # noqa: BLE001
                return {
                    "model_calls": model_calls,
                    "error": type(exc).__name__,
                    "termination": "error",
                }
        if response.usage:
            for key, value in response.usage.items():
                usage[key] += value
        if response.final:
            if response.final.decision != "review" and not {
                "read_application",
                "get_policy_index",
                "get_policy_version",
            }.issubset(counts):
                return {
                    "model_calls": model_calls,
                    "error": "MissingRequiredToolCalls",
                    "termination": "error",
                }
            return {
                "model_calls": model_calls,
                "final": response.final.model_dump(mode="json"),
                "termination": "success",
            }
        return {
            "model_calls": model_calls,
            "tool_request": response.tool.model_dump(mode="json"),
        }

    def tool_node(s: AgentState):
        nonlocal tool_calls
        if tool_calls >= config.max_tool_calls:
            return {"error": "ToolCallLimit", "termination": "budget"}
        request = s["tool_request"]
        name = request["name"]
        arguments = request["arguments"]
        history = deepcopy(s["messages"])
        history.append({"role": "assistant", "tool": deepcopy(request)})
        counts[name] += 1
        tool_calls += 1
        try:
            result = getattr(tools, name)(**arguments)
            checkpoint = Checkpoint(
                checkpoint_id=str(uuid4()),
                run_id=trace.run_id,
                parent_checkpoint_id=trace.checkpoints[-1].checkpoint_id
                if trace.checkpoints
                else None,
                message_history=history,
                tool_name=name,
                call_number=counts[name],
                pending_result=deepcopy(result),
                local_snapshot={
                    "tool_counts": dict(counts),
                    "model_calls": model_calls,
                    "tool_calls": tool_calls,
                },
            )
            trace.checkpoints.append(checkpoint)
            return {
                "messages": history,
                "pending_result": deepcopy(result),
                "tool_counts": dict(counts),
                "tool_calls": tool_calls,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "messages": history,
                "tool_counts": dict(counts),
                "tool_calls": tool_calls,
                "error": type(exc).__name__,
                "termination": "error",
            }

    def deliver_node(s: AgentState):
        messages = deepcopy(s["messages"])
        messages.append(
            {
                "role": "tool",
                "name": s["tool_request"]["name"],
                "result": deepcopy(s["pending_result"]),
            }
        )
        return {"messages": messages, "pending_result": None, "tool_request": None}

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
    try:
        state = graph.compile().invoke(
            state,
            config={
                "recursion_limit": 4
                * (config.max_model_calls + config.max_tool_calls + 1)
            },
        )
        if state["final"] is not None:
            trace.outcome = Outcome(**state["final"], model_calls=model_calls)
        else:
            trace.outcome = Outcome(
                error_type=state["error"] or "ExecutionError", model_calls=model_calls
            )
        trace.metadata["termination"] = state["termination"]
        trace.metadata["tool_calls"] = tool_calls
        trace.metadata["message_history"] = state["messages"]
    except Exception as exc:  # noqa: BLE001
        trace.outcome = Outcome(error_type=type(exc).__name__, model_calls=model_calls)
        trace.metadata["termination"] = "error"
        trace.metadata["tool_calls"] = tool_calls
    if usage:
        trace.metadata["token_usage"] = dict(usage)
    trace.outcome.latency_ms = (perf_counter() - start) * 1000
    return trace
