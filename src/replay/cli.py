import argparse
from pathlib import Path

from fixture_loading import load_cases, load_evaluations
from runner.branching import FaultSchedule
from runner.serialization import load_trace
from runtime.model import ExecutionConfig, OpenAIModel
from search.reduction import ReductionResult
from search.reproduction import ReproductionResult

from .bundle import export_bundle, load_bundle, save_bundle
from .execution import ReplayConfig, fresh_replay
from .playback import playback


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--case", required=True)
    export.add_argument("--database", required=True)
    export.add_argument("--source-run", required=True)
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--clean-trace", required=True)
    export.add_argument("--faulted-trace", required=True)
    export.add_argument(
        "--execution-source", required=True, choices=("scripted", "live")
    )
    export.add_argument("--confirmation")
    export.add_argument("--reduction")
    export.add_argument("--reduced-schedule")
    export.add_argument("--output", required=True)
    view = sub.add_parser("playback")
    view.add_argument("--bundle", required=True)
    view.add_argument("--output")
    fresh = sub.add_parser("fresh")
    fresh.add_argument("--bundle", required=True)
    fresh.add_argument("--case")
    fresh.add_argument(
        "--schedule", choices=("original", "reduced"), default="original"
    )
    fresh.add_argument("--model-budget", type=int)
    fresh.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.action == "export":
        case = next(
            (
                item
                for split in ("development", "heldout")
                for item in load_cases(split)
                if item.case_id == args.case
            ),
            None,
        )
        evaluation = next(
            (
                item
                for split in ("development", "heldout")
                for item in load_evaluations(split)
                if item.case_id == args.case
            ),
            None,
        )
        if case is None or evaluation is None:
            parser.error("case not found")
        confirmation = (
            ReproductionResult.model_validate_json(
                Path(args.confirmation).read_text(encoding="utf-8-sig")
            )
            if args.confirmation
            else None
        )
        reduction = (
            ReductionResult.model_validate_json(
                Path(args.reduction).read_text(encoding="utf-8-sig")
            )
            if args.reduction
            else None
        )
        reduced = (
            FaultSchedule.model_validate_json(
                Path(args.reduced_schedule).read_text(encoding="utf-8-sig")
            )
            if args.reduced_schedule
            else (reduction.best_schedule if reduction else None)
        )
        bundle = export_bundle(
            case,
            evaluation,
            args.database,
            args.source_run,
            args.checkpoint,
            load_trace(args.clean_trace),
            load_trace(args.faulted_trace),
            execution_source=args.execution_source,
            confirmation=confirmation,
            reduction=reduction,
            reduced_schedule=reduced,
        )
        save_bundle(bundle, args.output)
        print(bundle.payload.bundle_id)
    elif args.action == "playback":
        result = playback(load_bundle(args.bundle))
        if args.output:
            with Path(args.output).open("x", encoding="utf-8", newline="\n") as file:
                file.write(result.model_dump_json(indent=2) + "\n")
        else:
            print(result.model_dump_json(indent=2))
    else:
        bundle = load_bundle(args.bundle)
        expected_case = None
        if args.case:
            expected_case = next(
                (
                    item
                    for split in ("development", "heldout")
                    for item in load_cases(split)
                    if item.case_id == args.case
                ),
                None,
            )
            if expected_case is None:
                parser.error("case not found")
        adapter = OpenAIModel.from_env()
        config = ReplayConfig(
            execution_limits=ExecutionConfig.from_env(),
            total_model_request_budget=args.model_budget,
        )
        result = fresh_replay(
            bundle,
            adapter,
            config,
            args.output_dir,
            selected_schedule=args.schedule,
            expected_case=expected_case,
        )
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
