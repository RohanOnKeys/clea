from collections import defaultdict
from copy import deepcopy
from time import perf_counter
from uuid import uuid4

from contracts import Case, Checkpoint, ExecutionTrace, Outcome
from runtime.mock import MockTools, evaluate


def run_case(case: Case, tools=None) -> ExecutionTrace:
    started = perf_counter()
    trace = ExecutionTrace(
        run_id=str(uuid4()),
        case_id=case.case_id,
        metadata={"fixture_version": case.fixture_version},
    )
    history = [{"role": "user", "content": case.question}]
    state = {}
    counts = defaultdict(int)
    try:
        tools = tools if tools is not None else MockTools(case)

        def call(name, *args):
            counts[name] += 1
            history.append(
                {"role": "assistant", "tool_name": name, "arguments": list(args)}
            )
            result = getattr(tools, name)(*args)
            checkpoint = Checkpoint(
                checkpoint_id=str(uuid4()),
                run_id=trace.run_id,
                parent_checkpoint_id=trace.checkpoints[-1].checkpoint_id
                if trace.checkpoints
                else None,
                tool_name=name,
                call_number=counts[name],
                message_history=deepcopy(history),
                pending_result=deepcopy(result),
                local_snapshot=deepcopy(state),
            )
            trace.checkpoints.append(checkpoint)
            history.append(
                {"role": "tool", "tool_name": name, "result": deepcopy(result)}
            )
            state[name] = deepcopy(result)
            return result

        application = call("read_application")
        index = call("get_policy_index")
        version = index.get("current_version") if isinstance(index, dict) else None
        policy = (
            call("get_policy_version", version)
            if isinstance(version, str) and version
            else None
        )
        trace.outcome = evaluate(application, index, policy)
    except Exception as exc:  # noqa: BLE001 - retain partial traces for tool failures.
        trace.outcome = Outcome(error_type=type(exc).__name__)
        trace.metadata["error_message"] = str(exc)
    trace.outcome.latency_ms = (perf_counter() - started) * 1000
    return trace
