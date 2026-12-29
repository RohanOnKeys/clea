import argparse
import json

from fixture_loading import load_cases, load_evaluations
from runtime.model import ExecutionConfig, OpenAIModel
from verification import verify_trace

from .graph import run_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("S01", "S02"), default="S01")
    args = parser.parse_args()
    try:
        config = ExecutionConfig.from_env()
        adapter = OpenAIModel.from_env()
    except ValueError as exc:
        parser.error(str(exc))
    case = next(c for c in load_cases("development") if c.case_id == args.case)
    trace = run_agent(case, adapter, config)
    record = next(e for e in load_evaluations("development") if e.case_id == args.case)
    result = verify_trace(trace, record)
    print(
        json.dumps(
            {
                "decision": trace.outcome.decision,
                "cited_policy": trace.outcome.cited_policy,
                "model_calls": trace.outcome.model_calls,
                "token_usage": trace.metadata.get("token_usage"),
                "latency_ms": trace.outcome.latency_ms,
                "error_type": trace.outcome.error_type,
                "verification": result.model_dump(mode="json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
