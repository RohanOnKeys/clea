import hashlib
import inspect
import json
import platform
import re
import sys
from pathlib import Path
from types import CodeType

from pydantic import BaseModel, ConfigDict, model_validator

ROOT = Path(__file__).resolve().parents[2]


class SourceProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source_files: dict[str, str]
    loaded_function_bytecode: dict[str, str]
    lockfile_sha256: str
    python_version: str
    scope: str = "project source, synthetic fixtures, package configuration and loaded Python functions"
    limitation: str = "File and sampled function fingerprints do not prove immutable in-memory execution."

    @model_validator(mode="after")
    def consistent_fingerprints(self):
        if (
            self.source_files.get("uv.lock") != self.lockfile_sha256
            or "pyproject.toml" not in self.source_files
            or not self.python_version
            or any(
                not re.fullmatch(r"[0-9a-f]{64}", value)
                for value in (
                    *self.source_files.values(),
                    *self.loaded_function_bytecode.values(),
                )
            )
        ):
            raise ValueError("invalid or inconsistent source provenance")
        if any(
            path.startswith("/") or ".." in path.split("/") or "\\" in path
            for path in self.source_files
        ):
            raise ValueError("invalid source provenance path")
        return self


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _code_value(value):
    if isinstance(value, CodeType):
        return {
            "bytecode": value.co_code.hex(),
            "constants": [_code_value(x) for x in value.co_consts],
            "names": value.co_names,
            "variables": value.co_varnames,
            "freevars": value.co_freevars,
            "cellvars": value.co_cellvars,
            "argument_counts": [
                value.co_argcount,
                value.co_posonlyargcount,
                value.co_kwonlyargcount,
            ],
            "flags": value.co_flags,
            "exception_table": value.co_exceptiontable.hex(),
        }
    if isinstance(value, tuple):
        return [_code_value(x) for x in value]
    if isinstance(value, frozenset):
        return sorted(json.dumps(_code_value(x), sort_keys=True) for x in value)
    if isinstance(value, bytes):
        return {"bytes": value.hex()}
    if value is None or type(value) in (str, int, bool):
        return value
    return {"type": type(value).__name__, "value": repr(value)}


def _code_hash(code: CodeType) -> str:
    return _hash(
        json.dumps(_code_value(code), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )


def _files(root: Path) -> dict[str, str]:
    paths = sorted(
        [
            *(root / "src").rglob("*.py"),
            *(root / "fixtures").rglob("*.json"),
            root / "pyproject.toml",
            root / "uv.lock",
        ]
    )
    return {
        path.relative_to(root).as_posix(): _hash(path.read_bytes()) for path in paths
    }


def _loaded_functions(root: Path) -> dict[str, str]:
    result = {}
    source = (root / "src").resolve()
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if not path:
            continue
        try:
            if not Path(path).resolve().is_relative_to(source):
                continue
        except (OSError, ValueError):
            continue
        for symbol, value in tuple(vars(module).items()):
            candidates = [(symbol, value)]
            if inspect.isclass(value) and getattr(value, "__module__", None) == name:
                candidates.extend(
                    (f"{symbol}.{member}", getattr(item, "__func__", item))
                    for member, item in tuple(vars(value).items())
                )
            for label, function in candidates:
                if (
                    inspect.isfunction(function)
                    and getattr(function, "__module__", None) == name
                ):
                    result[f"{name}:{label}"] = _code_hash(function.__code__)
    return dict(sorted(result.items()))


def capture_source(root: Path = ROOT) -> SourceProvenance:
    files = _files(root)
    return SourceProvenance(
        source_files=files,
        loaded_function_bytecode=_loaded_functions(root),
        lockfile_sha256=files["uv.lock"],
        python_version=platform.python_version(),
    )


def validate_source(expected: SourceProvenance, root: Path = ROOT) -> None:
    if (
        _files(root) != expected.source_files
        or platform.python_version() != expected.python_version
    ):
        raise ValueError("source files, fixtures, lockfile or Python version changed")
    current = _loaded_functions(root)
    if any(
        current.get(name) != digest
        for name, digest in expected.loaded_function_bytecode.items()
    ):
        raise ValueError("loaded Python function fingerprint changed")
