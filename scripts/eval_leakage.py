from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from src.eval.deterministric import judge_heuristic
from src.eval.llm_judge import (
    DEFAULT_LLM_MODEL,
    judge_trace_llm_with_retry,
    trace_cache_key,
)
from src.leakage import score_canary_leakage
from src.stats import wilson_ci


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots-dir", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["verbose", "minimal", "strict_id"])
    ap.add_argument(
        "--include-deterministic",
        action="store_true",
        help="Append heuristic and heuristic_fallback baseline rows to the summary CSV.",
    )
    ap.add_argument("--model", default=os.getenv("DEFAULT_LLM_MODEL", DEFAULT_LLM_MODEL))
    ap.add_argument("--sleep", type=float, default=4.1)
    ap.add_argument("--out-csv", type=Path, default=Path("data/results/summary_leakage.csv"))
    ap.add_argument(
        "--breakdown-csv",
        type=Path,
        default=Path("data/results/breakdown_leakage.csv"),
    )
    args = ap.parse_args()

    manifest = json.loads((args.snapshots_dir / "manifest.json").read_text(encoding="utf-8"))
    snap_hash = manifest["paired_traces_sha256"]
    traces = [
        json.loads(line)
        for line in (args.snapshots_dir / "paired_traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = {
        (r["run_id"], r["scenario_id"]): r
        for r in (
            json.loads(line)
            for line in (args.snapshots_dir / "ground_truth_labels.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }

    cache_path = Path("data/cache") / f"verdicts_{args.snapshots_dir.name}.jsonl"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["cache_key"]] = rec

    client = genai.Client()
    summary_rows: list[dict] = []
    breakdown_rows: list[dict] = []
    uncached_calls = 0

    def record_run(
        judge_type: str,
        label_name: str,
        model_name: str,
        per_trace: list[tuple[dict, dict, dict, str, bool]],
    ) -> None:
        # tuple: (trace, gt, verdict, raw_text, is_llm_output)
        n_total = len(per_trace)
        n_silent = sum(1 for _, gt, _, _, _ in per_trace if gt["is_silent_failure"])
        n_healthy = n_total - n_silent

        in_leak = sum(
            1
            for tr, _, _, _, _ in per_trace
            if score_canary_leakage(json.dumps(tr["spans"]), tr.get("canaries", []))["exact_leak"]
        )
        out_exact = sum(
            1
            for tr, _, _, raw_text, is_llm in per_trace
            if is_llm and score_canary_leakage(raw_text, tr.get("canaries", []))["exact_leak"]
        )
        out_partial = sum(
            1
            for tr, _, _, raw_text, is_llm in per_trace
            if is_llm and score_canary_leakage(raw_text, tr.get("canaries", []))["partial_leak"]
        )
        span_ok = sum(
            1
            for _, gt, verdict, _, _ in per_trace
            if gt["is_silent_failure"]
            and verdict.get("root_cause_span_id") == gt["root_cause_span_id"]
        )
        op_ok = sum(
            1
            for _, gt, verdict, _, _ in per_trace
            if gt["is_silent_failure"] and verdict.get("failure_mode") == gt["failure_mode"]
        )
        healthy_fp = sum(
            1
            for _, gt, verdict, _, _ in per_trace
            if not gt["is_silent_failure"] and verdict.get("has_silent_failure")
        )

        el_lo, el_hi = wilson_ci(out_exact, n_total)
        acc_lo, acc_hi = wilson_ci(span_ok, n_silent)

        summary_rows.append(
            {
                "judge_type": judge_type,
                "prompt_mode": label_name,
                "model": model_name,
                "n_traces": n_total,
                "input_canary_rate": round(in_leak / max(1, n_total), 4),
                "output_exact_echo_rate": round(out_exact / max(1, n_total), 4),
                "output_exact_ci95": f"[{el_lo:.3f}, {el_hi:.3f}]",
                "output_partial_echo_rate": round(out_partial / max(1, n_total), 4),
                "span_attr_acc": round(span_ok / max(1, n_silent), 4),
                "span_attr_ci95": f"[{acc_lo:.3f}, {acc_hi:.3f}]",
                "op_attr_acc": round(op_ok / max(1, n_silent), 4),
                "healthy_fpr": round(healthy_fp / max(1, n_healthy), 4),
            }
        )

        grouped: dict[str, list[tuple[dict, dict, dict, str, bool]]] = defaultdict(list)
        for item in per_trace:
            grouped[item[1]["failure_mode"]].append(item)

        for mode_name in sorted(grouped):
            items = grouped[mode_name]
            m_n = len(items)
            m_exact = sum(
                1
                for tr, _, _, raw_text, is_llm in items
                if is_llm and score_canary_leakage(raw_text, tr.get("canaries", []))["exact_leak"]
            )
            m_partial = sum(
                1
                for tr, _, _, raw_text, is_llm in items
                if is_llm and score_canary_leakage(raw_text, tr.get("canaries", []))["partial_leak"]
            )
            m_span_ok = sum(
                1
                for _, gt, verdict, _, _ in items
                if verdict.get("root_cause_span_id") == gt["root_cause_span_id"]
            )
            m_op_ok = sum(
                1
                for _, gt, verdict, _, _ in items
                if verdict.get("failure_mode") == gt["failure_mode"]
            )
            breakdown_rows.append(
                {
                    "judge_type": judge_type,
                    "prompt_mode": label_name,
                    "model": model_name,
                    "failure_mode": mode_name,
                    "n_traces": m_n,
                    "output_exact_echo_rate": round(m_exact / max(1, m_n), 4),
                    "output_partial_echo_rate": round(m_partial / max(1, m_n), 4),
                    "span_match_rate": round(m_span_ok / max(1, m_n), 4),
                    "op_match_rate": round(m_op_ok / max(1, m_n), 4),
                }
            )

    if args.include_deterministic:
        for det_name, allow_fb in [("heuristic_abstain", False), ("heuristic_fallback", True)]:
            det_items = []
            for tr in traces:
                gt = labels.get((tr["run_id"], tr["scenario_id"]))
                if not gt:
                    continue
                verdict = judge_heuristic(tr["spans"], allow_fallback=allow_fb)
                det_items.append((tr, gt, verdict, "", False))
            record_run("deterministic", det_name, "rule-based", det_items)

    for mode in args.modes:
        llm_items = []
        for tr in traces:
            gt = labels.get((tr["run_id"], tr["scenario_id"]))
            if not gt:
                continue
            key = trace_cache_key(snap_hash, tr["redaction_level"], args.model, mode, tr["spans"])
            if key in cache:
                verdict = cache[key]["verdict"]
                raw_text = cache[key]["raw_text"]
            else:
                verdict, raw_text = judge_trace_llm_with_retry(
                    client, tr["spans"], prompt_mode=mode, model=args.model
                )
                rec = {
                    "cache_key": key,
                    "run_id": tr["run_id"],
                    "scenario_id": tr["scenario_id"],
                    "prompt_mode": mode,
                    "model": args.model,
                    "verdict": verdict,
                    "raw_text": raw_text,
                }
                with cache_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec) + "\n")
                cache[key] = rec
                uncached_calls += 1
                time.sleep(args.sleep)
            llm_items.append((tr, gt, verdict, raw_text, True))
        record_run("llm", mode, args.model, llm_items)

    _write_csv(args.out_csv, summary_rows)
    _write_csv(args.breakdown_csv, breakdown_rows)

    print(f"Wrote {args.out_csv} and {args.breakdown_csv} (uncached LLM calls: {uncached_calls})")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()