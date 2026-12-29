import argparse
from pathlib import Path

from fixture_loading import load_cases, load_evaluations
from runtime.model import ExecutionConfig, OpenAIModel

from .branching import FaultSchedule, compare_branches, create_branch
from .graph import resume_persistent, start_persistent
from .serialization import save_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=("S01", "S02"), required=True)
    parser.add_argument("--faults", required=True)
    parser.add_argument("--database", required=True)
    parser.add_argument("--clean-output", required=True)
    parser.add_argument("--faulted-output", required=True)
    parser.add_argument("--comparison-output", required=True)
    args = parser.parse_args()
    outputs = [
        Path(args.clean_output),
        Path(args.faulted_output),
        Path(args.comparison_output),
    ]
    if {Path(args.database).resolve(), Path(args.faults).resolve()} & {
        path.resolve() for path in outputs
    }:
        parser.error("database, fault schedule and output paths must be distinct")
    if len({path.resolve() for path in outputs}) != 3 or any(
        path.exists() or not path.parent.is_dir() for path in outputs
    ):
        parser.error(
            "output paths must be distinct, absent, and have existing parent directories"
        )
    schedule = FaultSchedule.model_validate_json(
        Path(args.faults).read_text(encoding="utf-8-sig")
    )
    from .branching import _schedule

    _schedule(schedule)
    adapter = OpenAIModel.from_env()
    config = ExecutionConfig.from_env()
    case = next(item for item in load_cases("development") if item.case_id == args.case)
    evaluation = next(
        item for item in load_evaluations("development") if item.case_id == args.case
    )
    parent = start_persistent(
        case, adapter, config, args.database, pause_before_delivery=True
    )
    if not parent.checkpoints:
        raise RuntimeError(f"source execution failed: {parent.outcome.error_type}")
    checkpoint_id = parent.checkpoints[-1].checkpoint_id
    clean = create_branch(case, adapter, args.database, parent.run_id, checkpoint_id)
    faulted = create_branch(
        case, adapter, args.database, parent.run_id, checkpoint_id, schedule
    )
    clean = resume_persistent(case, adapter, args.database, clean.run_id)
    faulted = resume_persistent(case, adapter, args.database, faulted.run_id)
    comparison = compare_branches(clean, faulted, evaluation)
    save_trace(clean, outputs[0])
    save_trace(faulted, outputs[1])
    with outputs[2].open("x", encoding="utf-8", newline="\n") as file:
        file.write(comparison.model_dump_json(indent=2) + "\n")
    print(comparison.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
