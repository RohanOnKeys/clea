import argparse
import os
from urllib.parse import urlsplit

from runtime.model import ExecutionConfig, OpenAIModel

from .engine import HELDOUT, make_config, run_experiment
from .scripted import ScriptedModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile", choices=("full", "reduced", "custom"), required=True
    )
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--method-requests", type=int, required=True)
    parser.add_argument("--global-requests", type=int)
    parser.add_argument("--screening-repeats", type=int, default=3)
    parser.add_argument("--confirmation-pairs", type=int, default=3)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--execution-source", choices=("scripted", "live"), required=True
    )
    args = parser.parse_args()
    if args.profile != "full" and not args.cases:
        parser.error("explicit --cases are required for reduced and custom profiles")
    if args.execution_source == "live" and args.global_requests is None:
        parser.error("live execution requires --global-requests")
    try:
        adapter = (
            ScriptedModel()
            if args.execution_source == "scripted"
            else OpenAIModel.from_env()
        )
        base = os.getenv("OPENAI_BASE_URL") if args.execution_source == "live" else None
        host = urlsplit(base).hostname if base else None
        config = make_config(
            experiment_id=args.experiment_id,
            profile=args.profile,
            case_ids=tuple(args.cases) if args.cases else HELDOUT,
            seeds=tuple(args.seeds) if args.seeds else None,
            model_identity=adapter.model,
            output_directory=args.output,
            execution_source=args.execution_source,
            method_request_ceiling=args.method_requests,
            global_request_budget=args.global_requests,
            candidate_budget=args.candidates,
            screening_repeats=args.screening_repeats,
            confirmation_pairs=args.confirmation_pairs,
            execution_limits=ExecutionConfig.from_env(),
            provider_identity=host,
        )
        result = run_experiment(config, adapter)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
