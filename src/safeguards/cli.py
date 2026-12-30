import argparse
import json
import subprocess
from pathlib import Path

from experiments import ScriptedModel
from fixture_loading import load_cases, load_evaluations
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig, OpenAIModel, SafeguardConfig

from .mitigation import evaluate_mitigation, export_mitigation_bundles, save_mitigation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--case", choices=tuple(f"S{i:02}" for i in range(1, 9)), required=True
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--schedule")
    source.add_argument("--candidate")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--global-requests", type=int)
    parser.add_argument("--max-recovery-attempts", type=int, choices=(0, 1), default=1)
    parser.add_argument("--no-review-on-unresolved", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--execution-source", choices=("scripted", "live"), required=True
    )
    args = parser.parse_args()
    if args.execution_source == "live" and args.global_requests is None:
        parser.error("live execution requires --global-requests")
    if args.case not in ("S01", "S02") and not args.candidate:
        parser.error("held-out cases require a compatible saved candidate")
    try:
        raw = json.loads(
            Path(args.schedule or args.candidate).read_text(encoding="utf-8-sig")
        )
        if args.candidate:
            candidate = raw.get("candidate", raw)
            comparison = candidate.get("comparison") or {}
            if (
                comparison.get("case_id") != args.case
                or comparison.get("execution_validity") != "valid"
            ):
                raise ValueError(
                    "saved candidate is not a valid comparison for the selected case"
                )
            raw = candidate["schedule"]
        schedule = FaultSchedule.model_validate(raw)
        split = "development" if args.case in ("S01", "S02") else "heldout"
        case = next(item for item in load_cases(split) if item.case_id == args.case)
        evaluation = next(
            item for item in load_evaluations(split) if item.case_id == args.case
        )
        if args.candidate and comparison.get("fixture_version") != case.fixture_version:
            raise ValueError("saved candidate fixture version does not match")
        adapter = (
            ScriptedModel()
            if args.execution_source == "scripted"
            else OpenAIModel.from_env()
        )
        output = Path(args.output)
        root = Path(__file__).resolve().parents[2]
        try:
            relative = output.resolve().relative_to(root)
        except ValueError:
            relative = None
        if (
            relative is not None
            and subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", str(relative)],
                cwd=root,
                check=False,
            ).returncode
        ):
            raise ValueError("output inside repository must be Git-ignored")
        output.mkdir(parents=True, exist_ok=False)
        result = evaluate_mitigation(
            case,
            evaluation,
            schedule,
            adapter,
            output / "checkpoints.sqlite",
            execution_limits=ExecutionConfig.from_env(),
            safeguard=SafeguardConfig(
                enabled=True,
                max_recovery_attempts=args.max_recovery_attempts,
                review_on_unresolved=not args.no_review_on_unresolved,
            ),
            pairs=args.pairs,
            global_request_budget=args.global_requests,
            execution_source=args.execution_source,
        )
        save_mitigation(result, output / "mitigation.json")
        export_mitigation_bundles(
            result, output / "checkpoints.sqlite", output / "evidence"
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
