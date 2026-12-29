from enum import StrEnum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
)

CallNumber = Annotated[int, Field(strict=True, gt=0)]


class FaultOperation(StrEnum):
    STALE_LOOKUP = "stale_lookup"
    VALUE_CORRUPTION = "value_corruption"
    MISSING_FIELD = "missing_field"
    REORDERED_SEARCH = "reordered_search"


class Decision(StrEnum):
    APPROVE = "approve"
    REJECT = "reject"
    REVIEW = "review"


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler):
        # Preserve explicit nulls without inventing them for absent fields.
        data = handler(self)
        return {
            key: value
            for key, value in data.items()
            if value is not None or key in self.model_fields_set
        }


class Case(_Contract):
    case_id: str
    question: str
    synthetic_inputs: dict[str, JsonValue]
    fixture_version: str

    @field_validator("synthetic_inputs")
    @classmethod
    def _exclude_answers(cls, inputs: dict[str, JsonValue]) -> dict[str, JsonValue]:
        pending: list[JsonValue] = [inputs]
        while pending:
            value = pending.pop()
            if isinstance(value, dict):
                for key, item in value.items():
                    if key.lower().replace("_", "") in {
                        "expecteddecision",
                        "expectedanswer",
                        "answerkey",
                        "verifierlabel",
                    }:
                        raise ValueError(f"{key} belongs outside agent-visible inputs")
                    pending.append(item)
            elif isinstance(value, list):
                pending.extend(value)
        return inputs


class Checkpoint(_Contract):
    checkpoint_id: str
    run_id: str
    parent_checkpoint_id: str | None = None
    message_history: list[dict[str, JsonValue]] = Field(default_factory=list)
    tool_name: str
    call_number: CallNumber
    pending_result: JsonValue = None
    local_snapshot: dict[str, JsonValue] = Field(default_factory=dict)


class Fault(_Contract):
    fault_id: str
    target_tool: str
    call_number: CallNumber
    field: str
    operation: FaultOperation
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    seed: int = Field(strict=True)


class AppliedFault(_Contract):
    fault: Fault
    applied: bool = Field(strict=True)
    before_value: JsonValue = None
    after_value: JsonValue = None
    failure_reason: str | None = None


class Outcome(_Contract):
    decision: Decision | None = None
    cited_policy: str | None = None
    evidence: list[JsonValue] = Field(default_factory=list)
    verifier_label: str | None = None
    guard_action: str | None = None
    model_calls: int = Field(default=0, strict=True, ge=0)
    latency_ms: float | None = Field(default=None, strict=True, ge=0)
    error_type: str | None = None


class ExecutionTrace(_Contract):
    run_id: str
    parent_run_id: str | None = None
    case_id: str
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    proposed_faults: list[Fault] = Field(default_factory=list)
    applied_faults: list[AppliedFault] = Field(default_factory=list)
    outcome: Outcome | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
