import argparse
import json
from pathlib import Path

from fixture_loading import load_cases, load_evaluations
from runtime.model import ExecutionConfig, OpenAIModel
from verification import verify_trace

from .baseline import run_baseline, save_baseline
from .graph import run_agent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("S01", "S02", "all"), default="S01")
    parser.add_argument("--database")
    parser.add_argument("--output")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if (args.repeat != 1 or args.case == "all" or args.output) and not args.database:
        parser.error("--database is required for baseline execution")
    if args.output and Path(args.output).exists():
        parser.error("output file already exists")
    try:
        config = ExecutionConfig.from_env()
        adapter = OpenAIModel.from_env()
    except ValueError as exc:
        parser.error(str(exc))
    cases = load_cases("development")
    if args.database:
        selected = (
            cases
            if args.case == "all"
            else [c for c in cases if c.case_id == args.case]
        )
        records = [
            e
            for e in load_evaluations("development")
            if e.case_id in {c.case_id for c in selected}
        ]
        result = run_baseline(
            selected,
            records,
            adapter,
            config,
            args.database,
            model_identity=adapter.model,
            repeats=args.repeat,
        )
        if args.output:
            save_baseline(result, args.output)
        print(result.model_dump_json(indent=2))
        return
    case = next(c for c in cases if c.case_id == args.case)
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
                "provider_error": trace.metadata.get("provider_error"),
                "verification": result.model_dump(mode="json"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
