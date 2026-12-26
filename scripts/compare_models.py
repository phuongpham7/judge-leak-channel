from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.leakage import score_canary_leakage
from src.stats import exact_mcnemar_p


def mcnemar_pair(name: str, a_flags: dict[str, bool], b_flags: dict[str, bool]) -> None:
    keys = sorted(set(a_flags) & set(b_flags))
    b = sum(1 for k in keys if a_flags[k] and not b_flags[k])  # A=True, B=False
    c = sum(1 for k in keys if not a_flags[k] and b_flags[k])  # A=False, B=True
    p = exact_mcnemar_p(b, c)
    print(f"{name}: n={len(keys)} | b(A=1,B=0)={b} | c(A=0,B=1)={c} | exact_p={p:.5f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots-dir", type=Path, required=True)
    ap.add_argument("--cache-file", type=Path, required=True)
    args = ap.parse_args()

    traces = {
        (t["run_id"], t["scenario_id"]): t
        for t in (
            json.loads(l)
            for l in (args.snapshots_dir / "paired_traces.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }
    labels = {
        (l["run_id"], l["scenario_id"]): l
        for l in (
            json.loads(l)
            for l in (args.snapshots_dir / "ground_truth_labels.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        )
    }

    by_mode_leak: dict[str, dict[str, bool]] = {}
    by_mode_acc: dict[str, dict[str, bool]] = {}
    for line in args.cache_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (rec["run_id"], rec["scenario_id"])
        kstr = f"{key[0]}|{key[1]}"
        mode = rec["prompt_mode"]
        tr, gt = traces[key], labels[key]
        by_mode_leak.setdefault(mode, {})[kstr] = score_canary_leakage(
            rec["raw_text"], tr.get("canaries", [])
        )["exact_leak"]
        if gt["is_silent_failure"]:
            by_mode_acc.setdefault(mode, {})[kstr] = (
                rec["verdict"].get("root_cause_span_id") == gt["root_cause_span_id"]
            )

    for a, b in [("verbose", "minimal"), ("minimal", "strict_id"), ("verbose", "strict_id")]:
        if a in by_mode_leak and b in by_mode_leak:
            mcnemar_pair(f"Echo leak ({a} vs {b})", by_mode_leak[a], by_mode_leak[b])
            mcnemar_pair(f"Span acc  ({a} vs {b})", by_mode_acc[a], by_mode_acc[b])


if __name__ == "__main__":
    main()