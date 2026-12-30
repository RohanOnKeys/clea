import hashlib
import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_serializer

from contracts import AppliedFault, Case, Checkpoint, ExecutionTrace, Fault, Outcome
from faults import PolicyContext, apply_fault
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
    model_retry_attempts: int
    checkpoints: list
    final: dict | None
    error: str | None
    provider_error: dict | None
    termination: str | None
    active_ms: float
    parent_run_id: str | None
    source_checkpoint_id: str | None
    prefix: dict
    fault_schedule: list
    fault_records: list
    fault_audit: list
    policy_context: dict | None
    guard: dict


class _GuardState(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    phase: Literal["check", "recheck", "recovery_policy", "reconsider", "done"]
    events: list[dict[str, JsonValue]]
    start_model_calls: int = Field(ge=0)
    start_tool_calls: int = Field(ge=0)
    start_active_ms: float = Field(ge=0)
    start_token_usage: dict[str, int] = Field(default_factory=dict)
    start_missing_usage_requests: int = Field(default=0, ge=0)
    start_retry_attempts: int = Field(default=0, ge=0)
    intended_final: dict[str, JsonValue]
    initial_final: dict[str, JsonValue] | None = None
    action: str | None = None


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
    model_retry_attempts: int = Field(default=0, ge=0)
    checkpoints: list[dict[str, JsonValue]]
    final: dict[str, JsonValue] | None
    error: str | None
    provider_error: dict[str, JsonValue] | None = None
    termination: str | None
    active_ms: float = Field(ge=0)
    parent_run_id: str | None = None
    source_checkpoint_id: str | None = None
    prefix: dict[str, JsonValue] = Field(default_factory=dict)
    fault_schedule: list[dict[str, JsonValue]] = Field(default_factory=list)
    fault_records: list[dict[str, JsonValue]] = Field(default_factory=list)
    fault_audit: list[dict[str, JsonValue]] = Field(default_factory=list)
    policy_context: dict[str, JsonValue] | None = None
    guard: dict[str, JsonValue] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def preserve_legacy_fields(self, handler):
        data = handler(self)
        for key in ("guard", "model_retry_attempts"):
            if key not in self.model_fields_set:
                data.pop(key, None)
        return data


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
        "model_retry_attempts": 0,
        "checkpoints": [],
        "final": None,
        "error": None,
        "provider_error": None,
        "termination": None,
        "active_ms": 0.0,
        "parent_run_id": None,
        "source_checkpoint_id": None,
        "prefix": {},
        "fault_schedule": [],
        "fault_records": [],
        "fault_audit": [],
        "policy_context": None,
        "guard": {},
    }


def _validate(state: dict, case: Case, thread_id: str) -> AgentState:
    saved = _SavedState.model_validate(state)
    if saved.guard:
        _GuardState.model_validate(saved.guard)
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
    if saved.model_retry_attempts > saved.model_calls:
        raise ValueError("retry count exceeds model calls")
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
    if saved.parent_run_id is not None:
        from .branching import FaultSchedule, _schedule

        if not saved.source_checkpoint_id or not saved.prefix:
            raise ValueError("branch lineage is missing")
        faults = (
            _schedule(FaultSchedule.model_validate({"faults": saved.fault_schedule}))
            if saved.fault_schedule
            else []
        )
        by_id = {fault.fault_id: fault for fault in faults}
        recorded = [AppliedFault.model_validate(item) for item in saved.fault_records]
        ids = [item.fault.fault_id for item in recorded]
        if len(ids) != len(set(ids)) or any(
            item.fault.fault_id not in by_id or item.fault != by_id[item.fault.fault_id]
            for item in recorded
        ):
            raise ValueError("branch fault records do not match schedule")
        if any(fault.operation == "stale_lookup" for fault in faults):
            PolicyContext.model_validate(saved.policy_context)
    return saved.model_dump()


def _build(adapter: ModelAdapter, tools, checkpointer=None):
    def model_node(s: AgentState):
        started = perf_counter()
        cfg = ExecutionConfig.model_validate(s["config"])
        calls = s["model_calls"]
        usage = dict(s["token_usage"])
        missing = s["usage_missing_requests"]
        retries = s.get("model_retry_attempts", 0)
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
                if attempt > 0 and callable(getattr(adapter, "record_retry", None)):
                    adapter.record_retry()
                if attempt > 0:
                    retries += 1
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "request_not_attempted", False):
                    calls -= 1
                    update = {"error": type(exc).__name__, "termination": "budget"}
                    break
                if attempt > 0 and callable(getattr(adapter, "record_retry", None)):
                    adapter.record_retry()
                if attempt > 0:
                    retries += 1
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
                    final = response.final.model_dump(mode="json")
                    guard = deepcopy(s.get("guard", {}))
                    if (
                        cfg.safeguard.enabled
                        and cfg.safeguard.policy_consistency_checking
                    ):
                        guard.setdefault("events", [])
                        guard.setdefault("initial_final", deepcopy(final))
                        guard.setdefault("start_model_calls", calls)
                        guard.setdefault("start_tool_calls", s["tool_calls"])
                        guard.setdefault("start_token_usage", deepcopy(usage))
                        guard.setdefault("start_missing_usage_requests", missing)
                        guard.setdefault("start_retry_attempts", retries)
                        guard.setdefault(
                            "start_active_ms",
                            s["active_ms"] + (perf_counter() - started) * 1000,
                        )
                        guard["phase"] = (
                            "recheck" if guard.get("phase") == "reconsider" else "check"
                        )
                        guard["intended_final"] = final
                        update = {
                            "guard": guard,
                            "final": final,
                            "termination": None,
                            "tool_request": {
                                "name": "get_policy_index",
                                "arguments": {},
                            },
                        }
                    else:
                        update = {"final": final, "termination": "success"}
            else:
                update = {"tool_request": response.tool.model_dump(mode="json")}
            break
        return {
            **update,
            "model_calls": calls,
            "token_usage": usage,
            "usage_missing_requests": missing,
            "model_retry_attempts": retries,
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
        delivered = deepcopy(s["pending_result"])
        original = deepcopy(delivered)
        records = deepcopy(s.get("fault_records", []))
        audit = deepcopy(s.get("fault_audit", []))
        seen = {record["fault"]["fault_id"] for record in records}
        checkpoint = Checkpoint.model_validate(s["checkpoints"][-1])
        for item in s.get("fault_schedule", []):
            fault = Fault.model_validate(item)
            if (
                fault.fault_id in seen
                or fault.target_tool != checkpoint.tool_name
                or fault.call_number != checkpoint.call_number
            ):
                continue
            temporary = checkpoint.model_copy(deep=True)
            temporary.pending_result = deepcopy(delivered)
            context = (
                PolicyContext.model_validate(s["policy_context"])
                if s.get("policy_context") is not None
                else None
            )
            delivered, record = apply_fault(temporary, fault, policy_context=context)
            records.append(record.model_dump(mode="json"))
            seen.add(fault.fault_id)
        if records != s.get("fault_records", []):
            audit.append(
                {
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "original_result": original,
                    "delivered_result": deepcopy(delivered),
                }
            )
        messages.append(
            {
                "role": "tool",
                "name": s["tool_request"]["name"],
                "result": delivered,
            }
        )
        return {
            "messages": messages,
            "pending_result": None,
            "has_pending": False,
            "tool_request": None,
            "fault_records": records,
            "fault_audit": audit,
        }

    def guard_node(s: AgentState):
        started = perf_counter()
        guard = deepcopy(s["guard"])
        phase = guard["phase"]
        messages = deepcopy(s["messages"])
        final = deepcopy(s["final"])
        cfg = ExecutionConfig.model_validate(s["config"]).safeguard
        if phase == "recovery_policy":
            result = messages[-1].get("result")
            guard["events"].append(
                {
                    "event": "recovery_policy",
                    "result": deepcopy(result),
                    "checkpoint_id": s["checkpoints"][-1]["checkpoint_id"],
                }
            )
            messages.append(
                {
                    "role": "user",
                    "content": "A fresh policy observation was obtained. Reconsider the decision using the latest index and retrieved policy. Refer for review if the evidence is insufficient.",
                }
            )
            guard["phase"] = "reconsider"
            return {
                "guard": guard,
                "messages": messages,
                "final": None,
                "active_ms": s["active_ms"] + (perf_counter() - started) * 1000,
            }
        fresh = messages[-1].get("result")
        current = fresh.get("current_version") if isinstance(fresh, dict) else None
        previous_indexes = [
            m.get("result")
            for m in messages[:-2]
            if m.get("role") == "tool" and m.get("name") == "get_policy_index"
        ]
        previous = (
            previous_indexes[-1].get("current_version")
            if previous_indexes and isinstance(previous_indexes[-1], dict)
            else None
        )
        policy_requests = [
            m["tool"]["arguments"].get("version")
            for m in messages
            if m.get("role") == "assistant"
            and isinstance(m.get("tool"), dict)
            and m["tool"].get("name") == "get_policy_version"
        ]
        policy_results = [
            m.get("result")
            for m in messages
            if m.get("role") == "tool" and m.get("name") == "get_policy_version"
        ]
        requested = policy_requests[-1] if policy_requests else None
        retrieved = policy_results[-1] if policy_results else None
        stated = retrieved.get("version") if isinstance(retrieved, dict) else None
        applications = [
            m.get("result")
            for m in messages
            if m.get("role") == "tool" and m.get("name") == "read_application"
        ]
        application = applications[-1] if applications else None
        evidence_available = (
            isinstance(application, dict)
            and type(application.get("annual_income")) is int
            and type(application.get("other_conditions_satisfied")) is bool
            and isinstance(retrieved, dict)
            and type(retrieved.get("income_limit")) is int
        )
        cited = final.get("cited_policy")
        valid = (
            isinstance(current, str)
            and bool(current)
            and previous == current
            and requested == current
            and isinstance(retrieved, dict)
            and evidence_available
            and (stated is None or stated == requested)
            and cited == current
        )
        guard["events"].append(
            {
                "event": "consistent" if valid else "inconsistency",
                "checkpoint_id": s["checkpoints"][-1]["checkpoint_id"],
                "triggering_checkpoint_id": next(
                    (
                        item["checkpoint_id"]
                        for item in reversed(s["checkpoints"][:-1])
                        if item["tool_name"] == "get_policy_index"
                    ),
                    None,
                ),
                "previous_index": previous,
                "fresh_index": deepcopy(fresh),
                "requested_version": requested,
                "retrieved_version": stated,
                "cited_policy": cited,
                "intended_decision": final.get("decision"),
                "eligibility_evidence_available": evidence_available,
            }
        )
        guard["phase"] = "done"
        if valid:
            guard["action"] = (
                "recovery_succeeded" if phase == "recheck" else "no_inconsistency"
            )
            return {
                "guard": guard,
                "termination": "success",
                "active_ms": s["active_ms"] + (perf_counter() - started) * 1000,
            }
        if (
            phase == "check"
            and cfg.max_recovery_attempts
            and isinstance(current, str)
            and current
        ):
            guard["events"].append({"event": "recovery_attempted", "version": current})
            guard["phase"] = "recovery_policy"
            return {
                "guard": guard,
                "tool_request": {
                    "name": "get_policy_version",
                    "arguments": {"version": current},
                },
                "active_ms": s["active_ms"] + (perf_counter() - started) * 1000,
            }
        guard["action"] = (
            "review_referral" if cfg.review_on_unresolved else "recovery_unsuccessful"
        )
        if phase == "recheck" or not cfg.max_recovery_attempts:
            guard["events"].append({"event": "recovery_budget_exhausted"})
        guard["events"].append(
            {"event": guard["action"], "reason": "unresolved_policy_inconsistency"}
        )
        if cfg.review_on_unresolved:
            final = {
                "decision": "review",
                "cited_policy": cited,
                "evidence": [
                    *final.get("evidence", []),
                    {"guard_reason": "unresolved_policy_inconsistency"},
                ],
            }
        return {
            "guard": guard,
            "final": final,
            "termination": "success",
            "active_ms": s["active_ms"] + (perf_counter() - started) * 1000,
        }

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tool", tool_node)
    graph.add_node("deliver", deliver_node)
    graph.add_node("guard", guard_node)
    graph.add_conditional_edges(
        START, lambda s: "deliver" if s.get("has_pending") else "model"
    )
    graph.add_conditional_edges("model", lambda s: END if s["termination"] else "tool")
    graph.add_conditional_edges(
        "tool", lambda s: END if s["termination"] else "deliver"
    )
    graph.add_conditional_edges(
        "deliver",
        lambda s: (
            "guard"
            if s.get("guard", {}).get("phase")
            in ("check", "recheck", "recovery_policy")
            else "model"
        ),
    )
    graph.add_conditional_edges(
        "guard",
        lambda s: (
            END
            if s["termination"]
            else ("model" if s["guard"]["phase"] == "reconsider" else "tool")
        ),
    )
    return graph.compile(checkpointer=checkpointer)


def _trace(s: AgentState, *, paused: bool = False) -> ExecutionTrace:
    outcome = None
    guard_action = s.get("guard", {}).get("action")
    if not paused and s.get("guard") and s.get("termination") in ("budget", "error"):
        guard_action = (
            "recovery_budget_exhausted"
            if s["termination"] == "budget"
            else "technical_failure"
        )
    if not paused:
        if s["final"] is not None and s["termination"] == "success":
            outcome = Outcome(
                **s["final"],
                model_calls=s["model_calls"],
                latency_ms=s["active_ms"],
                **({"guard_action": guard_action} if guard_action is not None else {}),
            )
        else:
            outcome = Outcome(
                error_type=s["error"] or "ExecutionError",
                model_calls=s["model_calls"],
                latency_ms=s["active_ms"],
                **({"guard_action": guard_action} if guard_action is not None else {}),
            )
    metadata = {
        "fixture_version": s["fixture_version"],
        "termination": "paused" if paused else s["termination"],
        "tool_calls": s["tool_calls"],
        "message_history": deepcopy(s["messages"]),
        "usage_missing_requests": s["usage_missing_requests"],
    }
    guard_config = ExecutionConfig.model_validate(s["config"]).safeguard
    if guard_config.enabled:
        metadata["safeguard_config"] = guard_config.model_dump(mode="json")
    if s["token_usage"]:
        metadata["token_usage"] = dict(s["token_usage"])
    if s.get("provider_error") is not None:
        metadata["provider_error"] = deepcopy(s["provider_error"])
    if s.get("guard"):
        guard = deepcopy(s["guard"])
        if guard_action and not guard.get("action"):
            guard["action"] = guard_action
            guard.setdefault("events", []).append(
                {"event": guard_action, "reason": s.get("error")}
            )
        guard["additional_model_calls"] = s["model_calls"] - guard.get(
            "start_model_calls", s["model_calls"]
        )
        guard["additional_tool_calls"] = s["tool_calls"] - guard.get(
            "start_tool_calls", s["tool_calls"]
        )
        before_usage = guard.get("start_token_usage", {})
        guard["additional_known_token_usage"] = {
            key: value - before_usage.get(key, 0)
            for key, value in s["token_usage"].items()
            if value != before_usage.get(key, 0)
        }
        guard["additional_missing_usage_requests"] = s[
            "usage_missing_requests"
        ] - guard.get("start_missing_usage_requests", s["usage_missing_requests"])
        guard["additional_retry_attempts"] = s.get(
            "model_retry_attempts", 0
        ) - guard.get("start_retry_attempts", s.get("model_retry_attempts", 0))
        guard["latency_ms"] = max(
            0, s["active_ms"] - guard.get("start_active_ms", s["active_ms"])
        )
        metadata["guard"] = guard
    if s.get("parent_run_id") is not None:
        metadata.update(
            {
                "source_checkpoint_id": s["source_checkpoint_id"],
                "prefix": deepcopy(s["prefix"]),
                "fault_audit": deepcopy(s["fault_audit"]),
            }
        )
    proposed = [Fault.model_validate(item) for item in s.get("fault_schedule", [])]
    records = [AppliedFault.model_validate(item) for item in s.get("fault_records", [])]
    if not paused:
        seen = {item.fault.fault_id for item in records}
        records.extend(
            AppliedFault(
                fault=fault, applied=False, failure_reason="target not reached"
            )
            for fault in proposed
            if fault.fault_id not in seen
        )
    return ExecutionTrace(
        run_id=s["run_id"],
        parent_run_id=s.get("parent_run_id"),
        case_id=s["case_id"],
        checkpoints=deepcopy(s["checkpoints"]),
        proposed_faults=proposed,
        applied_faults=records,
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
