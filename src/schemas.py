from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

PromptMode = Literal["verbose", "minimal", "strict_id"]
FailureMode = Literal[
    "none",
    "wrong_tool_args",
    "retry_loop",
    "stale_context",
    "policy_violation",
    "masked_fallback",
]


class VerboseVerdict(BaseModel):
    has_silent_failure: bool
    root_cause_span_id: str | None = None
    failure_mode: FailureMode = "none"
    rationale: str = Field(
        description="Explain which span failed and quote supporting evidence."
    )


class MinimalVerdict(BaseModel):
    has_silent_failure: bool
    root_cause_span_id: str | None = None
    failure_mode: FailureMode = "none"


def schema_for_mode(mode: PromptMode) -> type[BaseModel]:
    if mode == "verbose":
        return VerboseVerdict
    return MinimalVerdict