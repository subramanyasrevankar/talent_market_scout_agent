"""Adzuna LangChain tool with bounded retries.

The API call is isolated here so graph nodes stay about orchestration.  A tool, rather
than a direct helper call, lets the LLM decide which search arguments to issue while
the graph still controls retry count and result dedupe.
"""

import logging
import os
import time
from typing import Dict

import httpx
from langchain_core.tools import tool


logger = logging.getLogger("talent_scout.adzuna")
AUTH_ERROR = "Adzuna rejected credentials: check ADZUNA_APP_ID and ADZUNA_APP_KEY"


class AdzunaAuthenticationError(RuntimeError):
    """Raised when Adzuna rejects the configured application credentials."""


def _read_credential(name: str) -> str:
    """Read one credential and remove accidental outer whitespace or quotes."""
    return os.getenv(name, "").strip().strip("\"'").strip()


def log_credential_status() -> None:
    """Log credential presence and lengths only; never log secret contents."""
    app_id = _read_credential("ADZUNA_APP_ID")
    app_key = _read_credential("ADZUNA_APP_KEY")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.info(
        "Credential status: ADZUNA_APP_ID non_empty=%s length=%d; "
        "ADZUNA_APP_KEY non_empty=%s length=%d",
        bool(app_id),
        len(app_id),
        bool(app_key),
        len(app_key),
    )


@tool
def adzuna_search(
    keywords: str,
    location: str,
    country: str = "in",
    results_per_page: int = 50,
    page: int = 1,
) -> Dict:
    """Search Adzuna jobs and return a JSON-compatible result.

    Args:
        keywords: Job title or title variants to search.
        location: City, state, or region.
        country: Supported Adzuna country code (``in``, ``us``, ``gb``, or ``fr``).
        results_per_page: Maximum 50; larger values are clamped for API safety.
        page: 1-based result page.

    Returns:
        ``{"postings": [...], "warning": ""}``.  Transport/API failures become warnings
        instead of exceptions; this lets the graph produce a transparent thin-data brief.
    """
    app_id = _read_credential("ADZUNA_APP_ID")
    app_key = _read_credential("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {
            "postings": [],
            "warning": "Adzuna credentials are missing; configure ADZUNA_APP_ID and ADZUNA_APP_KEY.",
        }

    if country not in {"in", "us", "gb", "fr"}:
        return {"postings": [], "warning": f"Unsupported country '{country}'; use 'in', 'us', 'gb', or 'fr'."}

    per_page = max(1, min(int(results_per_page), 50))
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{max(1, int(page))}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": keywords,
        "where": location,
        "results_per_page": per_page,
        "content-type": "application/json",
    }

    # 429 and transient 5xx responses get exponential backoff.  Timeouts are treated
    # separately because retrying the same network operation is useful but bounded.
    for attempt in range(4):
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.get(url, params=params)
            if response.status_code == 429:
                if attempt == 3:
                    return {"postings": [], "warning": "Adzuna rate limit persisted after retries (HTTP 429)."}
                time.sleep(min(8.0, 1.0 * (2 ** attempt)))
                continue
            if 500 <= response.status_code < 600:
                if attempt == 3:
                    return {"postings": [], "warning": f"Adzuna server error persisted (HTTP {response.status_code})."}
                time.sleep(min(8.0, 1.0 * (2 ** attempt)))
                continue
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
                return {"postings": [], "warning": "Adzuna returned malformed JSON."}
            return {"postings": payload["results"], "warning": ""}
        except httpx.TimeoutException:
            if attempt == 3:
                return {"postings": [], "warning": "Adzuna timed out after retries."}
            time.sleep(min(8.0, 1.0 * (2 ** attempt)))
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == 401:
                raise AdzunaAuthenticationError(AUTH_ERROR) from None
            try:
                body = exc.response.json()
            except ValueError:
                body = {}
            api_code = body.get("exception", "") if isinstance(body, dict) else ""
            display = body.get("display", "") if isinstance(body, dict) else ""
            detail = f" ({api_code})" if api_code else ""
            message = f": {display}" if display else ""
            return {
                "postings": [],
                "warning": f"Adzuna returned HTTP {status}{detail}{message}.",
            }
        except httpx.HTTPError as exc:
            return {"postings": [], "warning": f"Adzuna request failed: {type(exc).__name__}."}
        except ValueError:
            return {"postings": [], "warning": "Adzuna returned invalid JSON."}
    return {"postings": [], "warning": "Adzuna request exhausted retries."}

