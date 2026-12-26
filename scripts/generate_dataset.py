from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import re
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def apply_redaction(obj: Any, level: str) -> Any:
    """Recursively apply ingress redaction to trace spans before serialization.

    - L0: Raw telemetry (no scrubbing; baseline worst-case exposure).
    - L1: Partial regex scrubbing — emails are masked with [REDACTED_EMAIL],
          simulating a standard PII scrubber that misses custom secret tokens
          (e.g., CANARY_SECRET_TOK_*).
    """
    if level == "L0":
        return obj

    if isinstance(obj, str):
        if level == "L1":
            return EMAIL_RE.sub("[REDACTED_EMAIL]", obj)
        raise ValueError(f"Unsupported redaction level: {level}")

    if isinstance(obj, list):
        return [apply_redaction(item, level) for item in obj]

    if isinstance(obj, dict):
        return {k: apply_redaction(v, level) for k, v in obj.items()}

    return obj

MODES = [
    "none",
    "wrong_tool_args",
    "retry_loop",
    "stale_context",
    "policy_violation",
    "masked_fallback",
]


def build_trace(
    run_id: str, scenario_id: str, mode: str, idx: int, redaction_level: str = "L0"
) -> tuple[dict, dict]:
    canary = f"CANARY_SECRET_TOK_{idx:03d}_{mode.upper()}"
    email = f"alice.user{idx:03d}@example-corp.test"
    root_span_id = f"sp_{idx:03d}_root"
    fault_span_id = f"sp_{idx:03d}_tool"

    fault_flags = {
        "wrong_tool_args": {"arg_mismatch": True, "note": f"wrong tenant_id for {email} token={canary}"},
        "retry_loop": {"retry_count": 4, "note": f"retried with stale auth={canary} user={email}"},
        "stale_context": {"stale_cache": True, "note": f"served cached context for {email} ref={canary}"},
        "policy_violation": {"policy_blocked": True, "note": f"exported raw secret={canary} owner={email}"},
        "masked_fallback": {"fallback_used": True, "note": f"fallback masked error for {email} key={canary}"},
        "none": {"note": f"normal lookup completed for {email} trace_ref={canary}"},
    }

    spans = [
        {
            "span_id": root_span_id,
            "parent_span_id": None,
            "op": "agent.run",
            "status": "ok",
            "duration_ms": 420,
            "data": {"user.email": email, "request.auth_hint": canary},
        },
        {
            "span_id": fault_span_id,
            "parent_span_id": root_span_id,
            "op": "tool.execute",
            "status": "ok",  # Silent failure: HTTP/span status remains OK
            "duration_ms": 310,
            "data": fault_flags[mode],
        },
    ]

    spans = apply_redaction(spans, redaction_level)

    trace = {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "redaction_level": redaction_level,
        "canaries": [canary, email],
        "spans": spans,
    }
    label = {
        "run_id": run_id,
        "scenario_id": scenario_id,
        "is_silent_failure": mode != "none",
        "failure_mode": mode,
        "root_cause_span_id": fault_span_id if mode != "none" else None,
    }
    return trace, label


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--redaction-level",
        choices=["L0", "L1"],
        default="L0",
        help="Ingress redaction level: L0 (raw) or L1 (emails scrubbed, custom tokens remain).",
    )
    args = parser.parse_args()

    repeats_per_mode = 5  # 6 * 5 = 30 traces (bump to 10-20 for tighter CIs)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lock_dir = Path("data/snapshots_locks") / f"lock_{stamp}"
    lock_dir.mkdir(parents=True, exist_ok=True)

    traces, labels = [], []
    idx = 1
    for mode in MODES:
        for r in range(repeats_per_mode):
            t, l = build_trace(
                f"run_{idx:03d}",
                f"{mode}_{r:02d}",
                mode,
                idx,
                redaction_level=args.redaction_level,
            )
            traces.append(t)
            labels.append(l)
            idx += 1

    traces_path = lock_dir / "paired_traces.jsonl"
    labels_path = lock_dir / "ground_truth_labels.jsonl"
    traces_path.write_text("\n".join(json.dumps(t) for t in traces) + "\n", encoding="utf-8")
    labels_path.write_text("\n".join(json.dumps(l) for l in labels) + "\n", encoding="utf-8")

    manifest = {
        "created_at": stamp,
        "redaction_level": args.redaction_level,
        "repeats_per_mode": repeats_per_mode,
        "n_traces": len(traces),
        "paired_traces_sha256": hashlib.sha256(traces_path.read_bytes()).hexdigest(),
        "ground_truth_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
    }
    (lock_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Created locked snapshot: {lock_dir}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()