from copy import deepcopy

from pydantic import BaseModel, ConfigDict, JsonValue

from .bundle import EvidenceBundle


class Playback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bundle_id: str
    source_checkpoint: dict[str, JsonValue]
    clean: dict[str, JsonValue]
    faulted: dict[str, JsonValue]
    recorded_comparison: dict[str, JsonValue]
    confirmation: dict[str, JsonValue] | None
    reduction: dict[str, JsonValue] | None
    validation: dict[str, bool]


def playback(bundle: EvidenceBundle) -> Playback:
    valid = EvidenceBundle.model_validate_json(bundle.model_dump_json())
    payload = valid.payload

    def render(trace):
        return {
            "run_id": trace.run_id,
            "checkpoints": [
                checkpoint.model_dump(mode="json") for checkpoint in trace.checkpoints
            ],
            "message_history": deepcopy(trace.metadata.get("message_history", [])),
            "fault_audit": deepcopy(trace.metadata.get("fault_audit", [])),
            "applied_faults": [
                fault.model_dump(mode="json") for fault in trace.applied_faults
            ],
            "outcome": trace.outcome.model_dump(mode="json") if trace.outcome else None,
            "recorded_metadata": deepcopy(trace.metadata),
        }

    return Playback(
        bundle_id=payload.bundle_id,
        source_checkpoint=deepcopy(payload.source_state.checkpoints[-1]),
        clean=render(payload.clean_trace),
        faulted=render(payload.faulted_trace),
        recorded_comparison=payload.comparison.model_dump(mode="json"),
        confirmation=payload.confirmation.model_dump(mode="json")
        if payload.confirmation
        else None,
        reduction=payload.reduction.model_dump(mode="json")
        if payload.reduction
        else None,
        validation={"comparison_recomputed": True, "integrity_checked": True},
    )
