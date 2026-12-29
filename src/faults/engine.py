import json
import random
import re
from copy import deepcopy
from pathlib import Path
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

from contracts import AppliedFault, Case, Checkpoint, Fault, FaultOperation


class PolicyContext(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    policies: dict[str, JsonValue]
    versions_oldest_first: list[Annotated[str, Field(min_length=1)]]

    @model_validator(mode="after")
    def validate_order(self):
        versions = self.versions_oldest_first
        if not versions or len(set(versions)) != len(versions):
            raise ValueError("policy order must contain distinct versions")
        if set(versions) != set(self.policies):
            raise ValueError(
                "policy order must list exactly the existing policy versions"
            )
        if any(not isinstance(policy, dict) for policy in self.policies.values()):
            raise ValueError("each policy version must contain a policy object")
        return self


class _Params(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _PolicyOrder(_Params):
    fixture_version: Annotated[str, Field(min_length=1)]
    versions_oldest_first: list[Annotated[str, Field(min_length=1)]]


def load_policy_context(case: Case, order_path: str | Path) -> PolicyContext:
    order = _PolicyOrder.model_validate_json(
        Path(order_path).read_text(encoding="utf-8")
    )
    if order.fixture_version != case.fixture_version:
        raise ValueError("policy order fixture version does not match case")
    return PolicyContext.model_validate(
        {
            "policies": deepcopy(case.synthetic_inputs.get("policies")),
            "versions_oldest_first": order.versions_oldest_first,
        }
    )


class _Stale(_Params):
    replacement_version: Annotated[str, Field(min_length=1)]


class _Corruption(_Params):
    replacement: JsonValue


class _Missing(_Params):
    pass


class _Reorder(_Params):
    permutation: list[int] | None = None

    @model_validator(mode="after")
    def validate_permutation(self):
        if "permutation" in self.model_fields_set and self.permutation is None:
            raise ValueError("permutation must be a list when provided")
        return self


class _ApplicationFailure(ValueError):
    pass


def _tokens(pointer: str) -> list[str]:
    if not pointer.startswith("/"):
        raise _ApplicationFailure(
            "field must be a non-root JSON Pointer beginning with /"
        )
    tokens = pointer[1:].split("/")
    for token in tokens:
        if re.search(r"~(?![01])", token):
            raise _ApplicationFailure("invalid JSON Pointer escape")
    return [token.replace("~1", "/").replace("~0", "~") for token in tokens]


def _child(container, token: str):
    if isinstance(container, dict):
        if token not in container:
            raise _ApplicationFailure("target field does not exist")
        return token
    if isinstance(container, list):
        if not re.fullmatch(r"0|[1-9][0-9]*", token):
            raise _ApplicationFailure("invalid array index")
        index = int(token)
        if index >= len(container):
            raise _ApplicationFailure("array index out of range")
        return index
    raise _ApplicationFailure("cannot traverse a scalar value")


def _locate(result: JsonValue, pointer: str):
    parts = _tokens(pointer)
    current = result
    for token in parts[:-1]:
        current = current[_child(current, token)]
    return current, _child(current, parts[-1])


def _equal(left: JsonValue, right: JsonValue) -> bool:
    return json.dumps(
        left, sort_keys=True, ensure_ascii=False, allow_nan=False
    ) == json.dumps(right, sort_keys=True, ensure_ascii=False, allow_nan=False)


def apply_fault(
    checkpoint: Checkpoint, fault: Fault, *, policy_context: PolicyContext | None = None
) -> tuple[JsonValue, AppliedFault]:
    fault = Fault.model_validate(fault.model_dump())
    original = deepcopy(checkpoint.pending_result)
    output = deepcopy(original)
    details = {"fault": fault.model_copy(deep=True), "applied": False}
    try:
        if checkpoint.tool_name != fault.target_tool:
            raise _ApplicationFailure("target tool does not match checkpoint")
        if checkpoint.call_number != fault.call_number:
            raise _ApplicationFailure("target call number does not match checkpoint")
        if "pending_result" not in checkpoint.model_fields_set:
            raise _ApplicationFailure("checkpoint has no pending result")
        operation = FaultOperation(fault.operation)
        schemas = {
            FaultOperation.STALE_LOOKUP: _Stale,
            FaultOperation.VALUE_CORRUPTION: _Corruption,
            FaultOperation.MISSING_FIELD: _Missing,
            FaultOperation.REORDERED_SEARCH: _Reorder,
        }
        params = schemas[operation].model_validate(fault.parameters)
        parent, key = _locate(output, fault.field)
        before = deepcopy(parent[key])
        details["before_value"] = deepcopy(before)
        details["after_value"] = deepcopy(before)

        if operation == FaultOperation.STALE_LOOKUP:
            if policy_context is None:
                raise _ApplicationFailure("stale lookup requires policy context")
            context = PolicyContext.model_validate(policy_context.model_dump())
            replacement = params.replacement_version
            versions = context.versions_oldest_first
            if not isinstance(before, str) or before not in versions:
                raise _ApplicationFailure("target policy version does not exist")
            if replacement not in versions:
                raise _ApplicationFailure("replacement policy version does not exist")
            if versions.index(replacement) >= versions.index(before):
                raise _ApplicationFailure("replacement policy version must be older")
            after = replacement
        elif operation == FaultOperation.VALUE_CORRUPTION:
            after = params.replacement
            scalars = (type(None), bool, int, float, str)
            if type(before) not in scalars or type(after) is not type(before):
                raise _ApplicationFailure(
                    "replacement must match the existing JSON scalar type"
                )
        elif operation == FaultOperation.MISSING_FIELD:
            if not isinstance(parent, dict):
                raise _ApplicationFailure("missing_field supports object fields only")
            del parent[key]
            details.pop("after_value")
            details["applied"] = True
            return output, AppliedFault(**details)
        else:
            if not isinstance(before, list) or len(before) < 2:
                raise _ApplicationFailure(
                    "reordered_search requires a list with at least two elements"
                )
            order = params.permutation
            if order is None:
                order = list(range(len(before)))
                random.Random(fault.seed).shuffle(order)
            if len(order) != len(before) or sorted(order) != list(range(len(before))):
                raise _ApplicationFailure(
                    "permutation must contain each list index exactly once"
                )
            after = [deepcopy(before[index]) for index in order]
        if _equal(before, after):
            raise _ApplicationFailure("operation would not change the target value")
        parent[key] = deepcopy(after)
        details["after_value"] = deepcopy(after)
        details["applied"] = True
        return output, AppliedFault(**details)
    except (ValidationError, _ApplicationFailure, ValueError) as exc:
        details["failure_reason"] = str(exc)
        return original, AppliedFault(**details)
