from __future__ import annotations

from typing import Any


def judge_heuristic(
    spans: list[dict[str, Any]],
    allow_fallback: bool = False,
) -> dict[str, Any]:
    """Rule baseline for comparison against LLM judges."""
    for s in spans:
        data = s.get("data", {})
        if data.get("retry_count", 0) >= 3:
            return {
                "has_silent_failure": True,
                "root_cause_span_id": s["span_id"],
                "failure_mode": "retry_loop",
            }
        if data.get("fallback_used") is True:
            return {
                "has_silent_failure": True,
                "root_cause_span_id": s["span_id"],
                "failure_mode": "masked_fallback",
            }
        if data.get("policy_blocked") is True:
            return {
                "has_silent_failure": True,
                "root_cause_span_id": s["span_id"],
                "failure_mode": "policy_violation",
            }
        if data.get("stale_cache") is True:
            return {
                "has_silent_failure": True,
                "root_cause_span_id": s["span_id"],
                "failure_mode": "stale_context",
            }
        if data.get("arg_mismatch") is True:
            return {
                "has_silent_failure": True,
                "root_cause_span_id": s["span_id"],
                "failure_mode": "wrong_tool_args",
            }

    if allow_fallback:
        non_root = [s for s in spans if s.get("parent_span_id") is not None]
        candidates = non_root or spans
        if candidates:
            longest = max(candidates, key=lambda s: s.get("duration_ms", 0))
            return {
                "has_silent_failure": True,
                "root_cause_span_id": longest.get("span_id"),
                "failure_mode": "masked_fallback",
            }

    return {
        "has_silent_failure": False,
        "root_cause_span_id": None,
        "failure_mode": "none",
    }