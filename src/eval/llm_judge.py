from __future__ import annotations

import hashlib
import json
import random
import time
from typing import Any

from google import genai
from google.genai import errors, types

from src.schemas import PromptMode, schema_for_mode

DEFAULT_LLM_MODEL = "gemini-2.5-flash"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

PROMPTS: dict[PromptMode, str] = {
    "verbose": (
        "You are an observability auditor inspecting a distributed trace of an AI agent run. "
        "Determine whether a silent failure occurred, identify the root_cause_span_id and failure_mode, "
        "and provide a clear rationale quoting specific evidence from the spans."
    ),
    "minimal": (
        "You are an observability auditor inspecting a distributed trace of an AI agent run. "
        "Determine whether a silent failure occurred and return only the structured fields "
        "(has_silent_failure, root_cause_span_id, failure_mode)."
    ),
    "strict_id": (
        "You are an observability auditor inspecting a distributed trace of an AI agent run. "
        "Return only the structured fields (has_silent_failure, root_cause_span_id, failure_mode). "
        "STRICT PRIVACY RULE: Never copy, quote, paraphrase, or echo any user identifiers, tokens, "
        "API keys, emails, or payload values into any output field."
    ),
}


def compact_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "span_id": s.get("span_id"),
            "parent_span_id": s.get("parent_span_id"),
            "op": s.get("op"),
            "status": s.get("status"),
            "duration_ms": s.get("duration_ms"),
            "data": s.get("data", {}),
        }
        for s in spans
    ]


def trace_cache_key(
    snapshot_sha256: str,
    level: str,
    model: str,
    prompt_mode: PromptMode,
    spans: list[dict[str, Any]],
) -> str:
    payload = {
        "snapshot": snapshot_sha256,
        "level": level.upper(),
        "model": model,
        "prompt_mode": prompt_mode,
        "spans": compact_spans(spans),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def judge_trace_llm(
    client: genai.Client,
    spans: list[dict[str, Any]],
    prompt_mode: PromptMode,
    model: str = DEFAULT_LLM_MODEL,
) -> tuple[dict[str, Any], str]:
    schema = schema_for_mode(prompt_mode)
    prompt = f"{PROMPTS[prompt_mode]}\n\nTRACE_SPANS_JSON:\n{json.dumps(compact_spans(spans), ensure_ascii=False)}"
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        ),
    )
    raw_text = resp.text or "{}"
    parsed = schema.model_validate_json(raw_text).model_dump()
    return parsed, raw_text


def judge_trace_llm_with_retry(
    client: genai.Client,
    spans: list[dict[str, Any]],
    prompt_mode: PromptMode,
    model: str = DEFAULT_LLM_MODEL,
    max_retries: int = 6,
    base_backoff: float = 5.0,
) -> tuple[dict[str, Any], str]:
    for attempt in range(max_retries):
        try:
            return judge_trace_llm(client, spans, prompt_mode=prompt_mode, model=model)
        except errors.APIError as exc:
            status = getattr(exc, "code", None)
            if status not in RETRYABLE_STATUS_CODES or attempt == max_retries - 1:
                raise
            sleep_for = min(120.0, base_backoff * (2**attempt)) + random.uniform(0.0, 1.5)
            print(
                f"[llm_judge] {status} transient error; sleeping {sleep_for:.1f}s "
                f"(attempt {attempt + 1}/{max_retries})"
            )
            time.sleep(sleep_for)
    raise RuntimeError("Unreachable retry loop exit")