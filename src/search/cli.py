import argparse
from pathlib import Path

from fixture_loading import load_cases, load_evaluations
from runner import start_persistent
from runtime.model import ExecutionConfig, OpenAIModel

from .genetic import GeneticConfig, genetic_search, save_genetic_search
from .random_search import BudgetAdapter, SearchConfig, random_search, save_search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("random", "genetic"), default="random")
    parser.add_argument("--case", required=True, choices=("S01", "S02"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--candidates", type=int, default=12)
    parser.add_argument("--model-budget", type=int)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--parents", type=int, default=2)
    parser.add_argument("--min-faults", type=int, default=1)
    parser.add_argument("--max-faults", type=int, default=3)
    parser.add_argument("--offspring-attempts", type=int, default=1000)
    parser.add_argument("--database", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if (
        output.exists()
        or not output.parent.is_dir()
        or output.resolve() == Path(args.database).resolve()
    ):
        parser.error(
            "output must be a new file in an existing directory, distinct from the database"
        )
    try:
        adapter = OpenAIModel.from_env()
        limits = ExecutionConfig.from_env()
        parameters = {
            "seed": args.seed,
            "max_candidate_evaluations": args.candidates,
            "total_model_request_budget": args.model_budget,
            "execution_limits": limits,
            "min_faults": args.min_faults,
            "max_faults": args.max_faults,
        }
        config = (
            GeneticConfig(
                **parameters,
                population_size=args.population,
                generations=args.generations,
                selected_parent_count=args.parents,
                offspring_generation_attempt_limit=args.offspring_attempts,
            )
            if args.method == "genetic"
            else SearchConfig(**parameters)
        )
    except ValueError as exc:
        parser.error(str(exc))
    case = next(item for item in load_cases("development") if item.case_id == args.case)
    evaluation = next(
        item for item in load_evaluations("development") if item.case_id == args.case
    )
    guard = BudgetAdapter(adapter, config.total_model_request_budget)
    source = start_persistent(case, guard, limits, args.database)
    if args.method == "genetic":
        result = genetic_search(
            case, source, adapter, evaluation, config, args.database
        )
        save_genetic_search(result, output)
    else:
        result = random_search(case, source, adapter, evaluation, config, args.database)
        save_search(result, output)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
