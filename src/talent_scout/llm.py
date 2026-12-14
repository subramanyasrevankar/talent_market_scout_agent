"""Groq model construction, bounded retries, and per-node usage estimates."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Callable, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel

from .schemas import ExtractedSkills, MarketBrief, NarrativeSchema


T = TypeVar("T")
# Thirty compact descriptions keep each extraction prompt bounded for free-tier limits.
SKILL_BATCH_SIZE = 25
SKILL_DESCRIPTION_CHARS = 150
GROQ_CALL_PAUSE_SECONDS = 1.0
TOKEN_BUDGET_TPM = 6500
_USAGE: dict[tuple[str, str], dict[str, int]] = {}
_TOKEN_HISTORY: list[tuple[float, int]] = []
_LOGGER = logging.getLogger("talent_scout.llm")
_LAST_GROQ_CALL_AT: float | None = None


def get_model() -> ChatGroq:
    """Create the primary model used for tool planning and final brief writing."""
    return ChatGroq(
        model=os.getenv("MODEL_NAME", "qwen/qwen3.8-27b").strip(),
        temperature=0,
        max_tokens=2048,
        reasoning_effort="low",
        timeout=30,
        max_retries=0,
    )


def get_skills_model() -> ChatGroq:
    """Use the verified primary model for extraction to share one rate-limit bucket."""
    return ChatGroq(
        model=os.getenv("SKILLS_MODEL_NAME", "qwen/qwen3.8-27b").strip(),
        temperature=0,
        max_tokens=1024,
        reasoning_effort="low",
        timeout=30,
        max_retries=0,
    )


def get_fallback_model() -> ChatGroq:
    """Create the one-shot model used only after primary brief generation is rate-limited."""
    model_name = os.getenv("FALLBACK_MODEL_NAME", "").strip()
    if not model_name:
        raise RuntimeError("FALLBACK_MODEL_NAME is not configured.")
    return ChatGroq(
        model=model_name,
        temperature=0,
        max_tokens=1024,
        reasoning_effort="low",
        timeout=30,
        max_retries=0,
    )


def _configured_model_name(model: object, env_name: str, default: str) -> str:
    """Prefer the instantiated model's name, while supporting small test doubles."""
    return str(
        getattr(model, "model_name", None)
        or getattr(model, "model", None)
        or os.getenv(env_name, default)
    )


def bind_adzuna_tool(model: BaseChatModel, tool: object) -> BaseChatModel:
    """Bind the jobs tool once and leave tool execution to the fetch node."""
    bind = getattr(model, "bind_tools", None)
    if bind is None:
        raise RuntimeError("The configured model does not support bind_tools.")
    return bind([tool])


def reset_usage_metrics() -> None:
    """Start a clean usage window for one CLI or sample run."""
    global _LAST_GROQ_CALL_AT
    _USAGE.clear()
    _LAST_GROQ_CALL_AT = None


def usage_snapshot() -> dict[tuple[str, str], dict[str, int]]:
    """Return a copy of accumulated calls and approximate token counts."""
    return {key: counts.copy() for key, counts in _USAGE.items()}


def log_usage_summary() -> None:
    """Log a per-node table of calls, estimated tokens, and waits."""
    if not _USAGE:
        _LOGGER.info("Groq usage table: no model calls were made.")
        return
    _LOGGER.info(
        "%-26s | %-28s | %5s | %8s | %8s | %8s | %7s | %7s",
        "Node",
        "Model",
        "Calls",
        "Input~",
        "Output~",
        "Total~",
        "Request",
        "Backoff",
    )
    _LOGGER.info("-" * 112)
    for (node, model_name), counts in sorted(_USAGE.items()):
        total = counts["input_tokens"] + counts["output_tokens"]
        _LOGGER.info(
            "%-26s | %-28s | %5d | %8d | %8d | %8d | %6.1fs | %6.1fs",
            node,
            model_name,
            counts["calls"],
            counts["input_tokens"],
            counts["output_tokens"],
            total,
            counts["request_ms"] / 1000,
            counts["backoff_ms"] / 1000,
        )


def _estimate_tokens(value: object) -> int:
    """Estimate tokens at roughly four characters each when provider metadata is absent."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value
    elif hasattr(value, "model_dump_json"):
        text = value.model_dump_json()
    elif hasattr(value, "content"):
        text = str(getattr(value, "content", ""))
    else:
        try:
            text = json.dumps(value, default=str)
        except (TypeError, ValueError):
            text = str(value)
    return math.ceil(len(text) / 4) if text else 0


def _provider_token_counts(response: object) -> tuple[int | None, int | None]:
    """Read usage metadata when available; structured wrappers often omit it."""
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        response_metadata = getattr(response, "response_metadata", {})
        usage = (
            response_metadata.get("token_usage")
            or response_metadata.get("usage")
            if isinstance(response_metadata, dict)
            else None
        )
    if not isinstance(usage, dict):
        return None, None
    input_tokens = usage.get("input_tokens", usage.get("prompt_tokens"))
    output_tokens = usage.get("output_tokens", usage.get("completion_tokens"))
    return (
        int(input_tokens) if isinstance(input_tokens, (int, float)) else None,
        int(output_tokens) if isinstance(output_tokens, (int, float)) else None,
    )


def _record_call(
    node: str,
    model_name: str,
    prompt: str,
    response: object | None,
    duration_ms: int,
) -> None:
    """Account for successful and failed requests without retaining prompt contents."""
    key = (node, model_name)
    counts = _USAGE.setdefault(
        key,
        {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "request_ms": 0,
            "backoff_ms": 0,
        },
    )
    counts["calls"] += 1
    counts["request_ms"] += duration_ms
    provider_input, provider_output = _provider_token_counts(response) if response is not None else (None, None)
    estimated_input = _estimate_tokens(prompt)
    call_in = (
        max(provider_input, estimated_input)
        if provider_input is not None
        else estimated_input
    )
    counts["input_tokens"] += call_in
    estimated_output = _estimate_tokens(response)
    call_out = (
        max(provider_output, estimated_output)
        if provider_output is not None
        else estimated_output
    )
    counts["output_tokens"] += call_out
    _TOKEN_HISTORY.append((time.monotonic(), call_in + call_out))


def _record_backoff(node: str, model_name: str, delay: float) -> None:
    """Track retry waits separately from request execution time."""
    counts = _USAGE.setdefault(
        (node, model_name),
        {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "request_ms": 0,
            "backoff_ms": 0,
        },
    )
    counts["backoff_ms"] += round(delay * 1000)


def _pace_groq_call(estimated_tokens: int = 0) -> None:
    """Space consecutive API calls and enforce trailing-60s token budget."""
    global _LAST_GROQ_CALL_AT
    now = time.monotonic()
    _TOKEN_HISTORY[:] = [(ts, tok) for ts, tok in _TOKEN_HISTORY if now - ts < 60.0]
    used_60s = sum(tok for _, tok in _TOKEN_HISTORY)
    if _TOKEN_HISTORY and used_60s + estimated_tokens > TOKEN_BUDGET_TPM:
        wait_s = max(0.1, 60.0 - (now - _TOKEN_HISTORY[0][0]))
        print(f"Pacing for Groq token limit, waiting {math.ceil(wait_s)}s", flush=True)
        time.sleep(wait_s)
        now = time.monotonic()
        _TOKEN_HISTORY[:] = [(ts, tok) for ts, tok in _TOKEN_HISTORY if now - ts < 60.0]
    if _LAST_GROQ_CALL_AT is not None:
        delay = max(0.0, GROQ_CALL_PAUSE_SECONDS - (now - _LAST_GROQ_CALL_AT))
        if delay:
            time.sleep(delay)
    _LAST_GROQ_CALL_AT = time.monotonic()


def _header_duration_seconds(value: str) -> float | None:
    """Parse common numeric, duration, or HTTP-date rate-limit header formats."""
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass

    try:
        date = parsedate_to_datetime(value)
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        pass

    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)", value.lower())
    if not matches:
        return None
    factors = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(amount) * factors[unit] for amount, unit in matches)


def _rate_limit_wait(exc: Exception, attempt: int) -> float:
    """Honor provider reset headers where possible, capped to keep a run bounded."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None)
    if headers:
        normalized = {str(key).lower(): str(value) for key, value in headers.items()}
        for header in (
            "retry-after",
            "x-ratelimit-reset-requests",
            "x-ratelimit-reset-tokens",
        ):
            if header in normalized:
                delay = _header_duration_seconds(normalized[header])
                if delay is not None:
                    return min(20.0, delay)
    return min(8.0, 1.0 * (2 ** attempt))


def _is_rate_limited(exc: Exception) -> bool:
    """Recognize Groq's common 429 exception representations."""
    text = str(exc).lower()
    return "429" in text or "rate limit" in text or "rate_limit" in text


def _is_json_validation_error(exc: Exception) -> bool:
    """Identify a provider rejection caused specifically by malformed JSON output."""
    text = str(exc).lower()
    body = getattr(exc, "body", None)
    if body is not None:
        text += " " + json.dumps(body, default=str).lower()
    return any(
        phrase in text
        for phrase in ("failed to validate json", "invalid json", "not valid json")
    )


def _call_with_429_backoff(
    call: Callable[[], T],
    label: str,
    *,
    node: str = "llm",
    model_name: str = "unknown",
    prompt: str = "",
    max_retries: int = 1,
) -> T:
    """Retry 429s once by default, honoring provider timing to bound wall-clock delay."""
    for attempt in range(max_retries + 1):
        _pace_groq_call(_estimate_tokens(prompt) + 512)
        started = time.perf_counter()
        try:
            response = call()
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            _record_call(node, model_name, prompt, None, elapsed_ms)
            if not _is_rate_limited(exc):
                raise
            if attempt >= max_retries:
                raise RuntimeError(f"Groq rate limit persisted while {label}.") from exc
            delay = _rate_limit_wait(exc, attempt)
            _record_backoff(node, model_name, delay)
            if delay:
                _LOGGER.warning(
                    "Waiting for Groq rate limit, retrying in %ds",
                    math.ceil(delay),
                )
            time.sleep(delay)
        else:
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            _record_call(node, model_name, prompt, response, elapsed_ms)
            return response
    raise RuntimeError(f"Groq call exhausted retries while {label}.")


def extract_skills(
    model: BaseChatModel,
    postings: list[dict],
    batch_size: int = SKILL_BATCH_SIZE,
) -> tuple[dict[str, int], list[str]]:
    """Extract skills from bounded snippets in large batches, then merge in Python."""
    warnings: list[str] = []
    extracted_batches: list[list[str]] = []
    extractor = getattr(model, "with_structured_output", None)
    if extractor is None:
        return {}, ["Configured LLM cannot use with_structured_output."]
    batch_size = min(SKILL_BATCH_SIZE, max(1, batch_size))
    model_name = _configured_model_name(
        model,
        "SKILLS_MODEL_NAME",
        "qwen/qwen3.8-27b",
    )

    described_postings = []
    for posting in postings:
        description = posting.get("description")
        if not isinstance(description, str) or not description.strip():
            continue
        described_postings.append(posting)

    if not described_postings:
        return {}, ["Skill extraction skipped because no postings have descriptions."]

    for start in range(0, len(described_postings), batch_size):
        batch = described_postings[start : start + batch_size]
        snippets = []
        for posting in batch:
            title = str(posting.get("title", ""))[:100]
            description = " ".join(posting["description"].split())[:SKILL_DESCRIPTION_CHARS]
            snippets.append(f"{title} :: {description}")
        prompt = (
            "List at most 10 concise employer-demanded technical, clinical, or domain "
            "skills explicitly named in these job excerpts. Merge spelling variants and "
            "exclude generic terms such as experience or team. Return only valid JSON "
            "with exactly one key, skills, whose value is an array of strings. "
            "Do not add prose or markdown.\n"
            + "\n".join(f"- {snippet}" for snippet in snippets)
        )

        def invoke_skills(user_prompt: str) -> object:
            return _call_with_429_backoff(
                lambda: extractor(ExtractedSkills, method="json_mode").invoke(
                    [HumanMessage(content=user_prompt)]
                ),
                "extracting skills",
                node="analyse.skill_extraction",
                model_name=model_name,
                prompt=user_prompt,
            )

        try:
            structured = invoke_skills(prompt)
        except Exception as exc:
            if not _is_json_validation_error(exc):
                if _is_rate_limited(exc):
                    warnings.append(
                        "Skill extraction stopped after Groq rate-limit retries; "
                        "remaining batches were skipped."
                    )
                else:
                    warnings.append(f"Skill extraction batch failed: {type(exc).__name__}.")
                extracted_batches.append([])
                if _is_rate_limited(exc):
                    break
                continue

            compact_snippets = []
            for posting in batch:
                title = str(posting.get("title", ""))[:80]
                description = " ".join(posting["description"].split())[:SKILL_DESCRIPTION_CHARS]
                compact_snippets.append(f"{title} :: {description}")
            retry_prompt = (
                "Return only valid JSON with exactly one key named skills and an array "
                "of at most 10 skill-name strings. No prose or markdown. Merge variants "
                "and omit generic words.\n"
                + "\n".join(f"- {snippet}" for snippet in compact_snippets)
            )
            try:
                structured = invoke_skills(retry_prompt)
                warnings.append("Skill extraction recovered after retrying malformed JSON with a shorter prompt.")
            except Exception as retry_exc:
                if _is_rate_limited(retry_exc):
                    warnings.append(
                        "Skill extraction stopped after Groq rate-limit retries; "
                        "remaining batches were skipped."
                    )
                else:
                    warnings.append(
                        f"Skill extraction retry failed: {type(retry_exc).__name__}."
                    )
                extracted_batches.append([])
                if _is_rate_limited(retry_exc):
                    break
                continue

        try:
            values = (
                structured.get("skills", [])
                if isinstance(structured, dict)
                else getattr(structured, "skills", [])
            )
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, (list, tuple)):
                values = []
            extracted_batches.append([str(skill) for skill in values if str(skill).strip()])
        except Exception as exc:
            if _is_rate_limited(exc):
                warnings.append("Skill extraction failed after Groq rate-limit retries.")
            else:
                warnings.append(f"Skill extraction batch failed: {type(exc).__name__}.")
            extracted_batches.append([])

    from .analysis import merge_skill_batches

    counts = merge_skill_batches(extracted_batches, described_postings)
    return counts, warnings


def generate_narrative(
    model: BaseChatModel,
    prompt: str,
) -> tuple[NarrativeSchema | None, list[str], str | None]:
    """Generate only summary + outlook_reason via a tiny 2-field Pydantic schema."""
    primary_name = _configured_model_name(model, "MODEL_NAME", "qwen/qwen3.8-27b")
    try:
        structured_model = model.with_structured_output(NarrativeSchema)
        result = _call_with_429_backoff(
            lambda: structured_model.invoke([HumanMessage(content=prompt)]),
            "generating narrative",
            node="brief.narrative",
            model_name=primary_name,
            prompt=prompt,
        )
        return NarrativeSchema.model_validate(result), [], primary_name
    except Exception as exc:
        return None, [f"Narrative generation failed: {type(exc).__name__}."], primary_name


def generate_structured_brief(
    model: BaseChatModel,
    prompt: str,
) -> tuple[MarketBrief | None, list[str], str | None, bool]:
    """Validate a brief; retry malformed output, or try one fallback model after 429s."""
    warnings: list[str] = []
    primary_name = _configured_model_name(model, "MODEL_NAME", "openai/gpt-oss-20b")
    structured_model = model.with_structured_output(MarketBrief)

    for attempt in range(2):
        try:
            result = _call_with_429_backoff(
                lambda: structured_model.invoke([HumanMessage(content=prompt)]),
                "generating the brief",
                node="brief.primary",
                model_name=primary_name,
                prompt=prompt,
            )
            return MarketBrief.model_validate(result), warnings, primary_name, False
        except Exception as exc:
            if _is_rate_limited(exc):
                fallback_name = os.getenv("FALLBACK_MODEL_NAME", "").strip()
                warnings.append(
                    f"Primary model '{primary_name}' remained rate-limited after retries."
                )
                if not fallback_name:
                    warnings.append("FALLBACK_MODEL_NAME is not configured; deterministic brief used.")
                    break
                if fallback_name == primary_name:
                    warnings.append("FALLBACK_MODEL_NAME matches the primary model; deterministic brief used.")
                    break
                warnings.append(f"Trying configured fallback model '{fallback_name}' once.")
                try:
                    fallback_model = get_fallback_model()
                    fallback_structured = fallback_model.with_structured_output(MarketBrief)
                    result = _call_with_429_backoff(
                        lambda: fallback_structured.invoke([HumanMessage(content=prompt)]),
                        "generating the brief with the fallback model",
                        node="brief.fallback",
                        model_name=fallback_name,
                        prompt=prompt,
                        max_retries=0,
                    )
                    return MarketBrief.model_validate(result), warnings, fallback_name, True
                except Exception as fallback_exc:
                    if _is_rate_limited(fallback_exc):
                        warnings.append("Fallback model was also rate-limited; deterministic brief used.")
                    else:
                        warnings.append(
                            f"Fallback model failed validation or initialization "
                            f"({type(fallback_exc).__name__}); deterministic brief used."
                        )
                break

            warnings.append(
                f"Structured brief validation failed (attempt {attempt + 1}/2): "
                f"{type(exc).__name__}."
            )
            if "badrequest" in type(exc).__name__.lower() or "400" in str(exc):
                break
    return None, warnings, None, False
