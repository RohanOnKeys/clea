import argparse
import subprocess
from pathlib import Path

from replay import ReplayResult

from .core import (
    build_report,
    load_bundle,
    load_experiment_artifacts,
    load_mitigation,
    load_reduction,
    load_replay,
    save_analytics,
    save_matrix_csv,
    summarize_reduction,
)


def _reference(path, base):
    try:
        return Path(path).resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--reduction", action="append", default=[])
    parser.add_argument("--mitigation", action="append", default=[])
    parser.add_argument("--bundle", action="append", default=[])
    parser.add_argument("--replay", action="append", default=[])
    parser.add_argument("--execution-source", choices=("scripted", "live"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv")
    args = parser.parse_args()
    try:
        output = Path(args.output)
        if output.exists() or (args.csv and Path(args.csv).exists()):
            raise FileExistsError("output already exists")
        if args.csv and Path(args.csv).resolve() == output.resolve():
            raise ValueError("JSON and CSV outputs must be different paths")
        repository = Path(__file__).resolve().parents[2]
        for destination in (output, *([Path(args.csv)] if args.csv else [])):
            if destination.resolve().is_relative_to(Path(args.experiment).resolve()):
                raise ValueError(
                    "output may not be written inside the input experiment"
                )
            if destination.resolve().is_relative_to(repository):
                relative = destination.resolve().relative_to(repository)
                if subprocess.run(
                    ["git", "check-ignore", "-q", "--no-index", str(relative)],
                    cwd=repository,
                    check=False,
                ).returncode:
                    raise ValueError(
                        "repository-local analytics output must be Git-ignored"
                    )
        experiment = load_experiment_artifacts(args.experiment)
        if (
            args.execution_source
            and experiment.config.execution_source != args.execution_source
        ):
            raise ValueError("experiment does not match execution-source filter")
        reductions = [load_reduction(path) for path in args.reduction]
        mitigations = [load_mitigation(path) for path in args.mitigation]
        bundles = [load_bundle(path) for path in args.bundle]
        replays = []
        for path in args.replay:
            preliminary = ReplayResult.model_validate_json(
                Path(path).read_text(encoding="utf-8")
            )
            matches = [
                b for b in bundles if b.payload.bundle_id == preliminary.bundle_id
            ]
            if len(matches) != 1:
                raise ValueError("fresh replay requires its matching evidence bundle")
            replays.append(load_replay(path, matches[0]))
        if args.execution_source and any(
            item.execution_source != args.execution_source for item in mitigations
        ):
            raise ValueError("mitigation does not match execution-source filter")
        if args.execution_source and any(
            item.payload.execution_source != args.execution_source for item in bundles
        ):
            raise ValueError("bundle does not match execution-source filter")
        if args.execution_source and replays:
            raise ValueError(
                "fresh replay execution source is unavailable and cannot be filtered"
            )
        if args.execution_source and any(
            summarize_reduction(item)["execution_source"] != args.execution_source
            for item in reductions
        ):
            raise ValueError(
                "reduction execution source is unavailable or does not match filter"
            )
        references = {"experiment": _reference(args.experiment, output.parent)}
        for kind, paths in (
            ("reduction", args.reduction),
            ("mitigation", args.mitigation),
            ("bundle", args.bundle),
            ("replay", args.replay),
        ):
            references.update(
                {
                    f"{kind}:{index}": _reference(path, output.parent)
                    for index, path in enumerate(paths)
                }
            )
        result = build_report(
            experiment,
            reductions=reductions,
            mitigations=mitigations,
            bundles=bundles,
            replays=replays,
            references=references,
        )
        if any(value is None for value in references.values()):
            result.warnings.append(
                "Some input paths are outside the output directory and have no portable reference."
            )
        save_analytics(result, output)
        if args.csv:
            save_matrix_csv(result, args.csv)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
