import argparse
import json
from pathlib import Path

from contracts import Decision
from fixture_loading import load_cases, load_evaluations
from runner.branching import FaultSchedule
from runtime.model import ExecutionConfig, OpenAIModel

from .genetic import GeneticResult
from .random_search import SearchResult
from .reduction import (
    ReductionConfig,
    candidate_from_search,
    reduce_faults,
    save_reduction,
)
from .reproduction import ConfirmationConfig, ConfirmationEvaluator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=("S01", "S02"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--schedule")
    inputs.add_argument("--search-result")
    parser.add_argument("--candidate-index", type=int, default=1)
    parser.add_argument("--target", choices=("approve", "reject"), required=True)
    parser.add_argument("--subset-budget", type=int, default=12)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--model-budget", type=int)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if (
        output.exists()
        or not output.parent.is_dir()
        or output.resolve()
        in {
            Path(args.database).resolve(),
            Path(args.schedule or args.search_result).resolve(),
        }
    ):
        parser.error(
            "output must be a new file in an existing directory, distinct from all inputs"
        )
    case = next(item for item in load_cases("development") if item.case_id == args.case)
    evaluation = next(
        item for item in load_evaluations("development") if item.case_id == args.case
    )
    try:
        adapter = OpenAIModel.from_env()
        limits = ExecutionConfig.from_env()
        config = ReductionConfig(
            max_subset_evaluations=args.subset_budget,
            confirmation_pairs=args.pairs,
            total_model_request_budget=args.model_budget,
            execution_limits=limits,
        )
        provenance = {}
        if args.schedule:
            schedule = FaultSchedule.model_validate_json(
                Path(args.schedule).read_text(encoding="utf-8-sig")
            )
        else:
            data = json.loads(Path(args.search_result).read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("search result must be a JSON object")
            if data.get("method") == "seeded_genetic":
                search_result = GeneticResult.model_validate(data)
            elif data.get("method") == "seeded_random":
                search_result = SearchResult.model_validate(data)
            else:
                raise ValueError("unknown search result method")
            candidate, provenance = candidate_from_search(
                search_result, args.candidate_index
            )
            if (
                provenance["case_id"] != case.case_id
                or provenance["fixture_version"] != case.fixture_version
            ):
                raise ValueError(
                    "search candidate does not match case and fixture version"
                )
            if (
                provenance["model_identity"] is not None
                and provenance["model_identity"] != adapter.model
            ):
                raise ValueError(
                    "search candidate model does not match configured model"
                )
            if search_result.config.execution_limits != limits:
                raise ValueError(
                    "search candidate execution limits do not match configured limits"
                )
            if candidate.comparison.faulted_verification.observed_decision != Decision(
                args.target
            ):
                raise ValueError("target does not match candidate wrong decision")
            schedule = candidate.schedule
        evaluator = ConfirmationEvaluator(
            case,
            adapter,
            evaluation,
            args.database,
            ConfirmationConfig(
                confirmation_pairs=config.confirmation_pairs,
                total_model_request_budget=config.total_model_request_budget,
                execution_limits=limits,
            ),
        )
        result = reduce_faults(
            schedule, Decision(args.target), evaluator, config, provenance=provenance
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    save_reduction(result, output)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
