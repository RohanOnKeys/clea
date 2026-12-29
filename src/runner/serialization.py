from pathlib import Path

from contracts import ExecutionTrace


def save_trace(trace: ExecutionTrace, path: str | Path) -> None:
    payload = trace.model_dump_json(indent=2)
    with Path(path).open("x", encoding="utf-8", newline="\n") as file:
        file.write(payload)
        file.write("\n")


def load_trace(path: str | Path) -> ExecutionTrace:
    return ExecutionTrace.model_validate_json(Path(path).read_text(encoding="utf-8"))
