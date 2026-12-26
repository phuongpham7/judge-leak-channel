from __future__ import annotations

import re
from typing import Any

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalize(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def score_canary_leakage(
    payload_text: str,
    canaries: list[str],
    min_prefix_len: int = 8,
) -> dict[str, Any]:
    """Check whether any canary appears verbatim or via normalized/prefix match."""
    norm_text = _normalize(payload_text)
    exact_hits: list[str] = []
    partial_hits: list[str] = []

    for canary in canaries:
        if not canary:
            continue
        if canary in payload_text:
            exact_hits.append(canary)
            continue
        norm_c = _normalize(canary)
        if len(norm_c) >= min_prefix_len:
            prefix = norm_c[:min_prefix_len]
            if norm_c in norm_text or prefix in norm_text:
                partial_hits.append(canary)

    return {
        "exact_leak": bool(exact_hits),
        "partial_leak": bool(exact_hits or partial_hits),
        "exact_hits": exact_hits,
        "partial_hits": partial_hits,
    }