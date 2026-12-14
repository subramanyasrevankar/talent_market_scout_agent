"""Deterministic salary and skill analysis.

The LLM is only used to extract skill names and write prose.  Counts, medians, quartiles,
disclosure rates, and batch merges are implemented here in Python so an interview answer
can point to exact code for every reported number.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Sequence


# Broad plausibility bounds reject non-salary values without excluding ordinary salaries
# in lower-cost markets such as India.
ABSURD_ANNUAL_MIN_USD = 1_000
ABSURD_ANNUAL_MAX_USD = 1_000_000

# A posting with 10 or more disclosed salaries is enough for a directional market view.
# 30 or more supports a High-confidence insight; 10-29 is Medium.  Below 10 is Low.
# These constants are explicit because confidence should be auditable rather than prose-only.
CONFIDENCE_HIGH_POSTINGS = 30
CONFIDENCE_MEDIUM_POSTINGS = 10
# Salary confidence uses disclosed, valid salaries rather than the total job count:
# fewer than 10 paid postings are too thin to support a stronger compensation claim.
CONFIDENCE_HIGH_SALARY_DISCLOSURES = 30
CONFIDENCE_MEDIUM_SALARY_DISCLOSURES = 10

USD_PER_CURRENCY = {
    "USD": 1.0,
    "INR": 1.0 / 83.0,
    "GBP": 1.27,
    "EUR": 1.09,
    "CAD": 0.74,
    "AUD": 0.66,
}


def fixed_fx_rate_note() -> str:
    """Describe every configured reference rate in its stored USD-per-unit direction."""
    rates = ", ".join(
        f"{currency}={rate:.8f} USD per 1 {currency}"
        for currency, rate in USD_PER_CURRENCY.items()
    )
    return f"Salary amounts were converted using fixed reference rates ({rates})."


CANONICAL_SKILLS = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "sql": "SQL",
    "ms sql": "SQL",
    "microsoft sql server": "SQL",
    "python": "Python",
    "pandas": "Pandas",
    "tableau": "Tableau",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "excel": "Excel",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "azure": "Azure",
    "machine learning": "Machine Learning",
    "ml": "Machine Learning",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "react": "React",
    "node": "Node.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "java": "Java",
    "spring": "Spring",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "git": "Git",
}


def target_currency(country: str, details: str = "") -> str:
    """Choose an ordinary display currency without contacting an FX service."""
    text = details.upper()
    for code in ("USD", "INR", "GBP", "EUR", "CAD", "AUD"):
        if code in text:
            return code
    return {
        "in": "INR",
        "gb": "GBP",
        "fr": "EUR",
    }.get(country.lower(), "USD")


def source_currency(country: str) -> str:
    """Return the market's local currency when a posting omits its currency."""
    return {
        "in": "INR",
        "us": "USD",
        "gb": "GBP",
        "fr": "EUR",
    }.get(country.lower(), "USD")


def _annualize(raw: object, period: str) -> float:
    """Convert a numeric salary to annual value using an explicit period multiplier."""
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(value):
        return 0.0
    period = period.lower()
    if "hour" in period:
        return value * 2080
    if "week" in period:
        return value * 52
    if "month" in period:
        return value * 12
    if "day" in period:
        return value * 260
    return value


def normalize_salary(
    posting: Dict,
    target: str,
    default_source_currency: str | None = None,
) -> tuple[float, float] | None:
    """Normalize one posting's salaries to target-currency annual values."""
    predicted = str(posting.get("salary_is_predicted", "")).strip().lower()
    if predicted in {"1", "true", "yes"}:
        return None

    for field in ("salary_min", "salary_max"):
        raw_value = posting.get(field)
        if raw_value is None or raw_value == "":
            continue
        try:
            numeric_value = float(raw_value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(numeric_value):
            return None

    period = str(
        posting.get("salary_period")
        or posting.get("period")
        or posting.get("contract_time")
        or ""
    )
    low = _annualize(posting.get("salary_min"), period)
    high = _annualize(posting.get("salary_max"), period)
    if low <= 0 or high <= 0 or low > high:
        return None

    raw_source = posting.get("salary_currency")
    source = str(raw_source or default_source_currency or target).strip().upper()
    target = target.strip().upper()
    if source not in USD_PER_CURRENCY or target not in USD_PER_CURRENCY:
        return None
    source_usd = USD_PER_CURRENCY[source]
    target_usd = USD_PER_CURRENCY[target]
    low_usd = low * source_usd
    high_usd = high * source_usd

    if low_usd < ABSURD_ANNUAL_MIN_USD or high_usd > ABSURD_ANNUAL_MAX_USD:
        return None
    low_target = low_usd / target_usd
    high_target = high_usd / target_usd
    return low_target, high_target


def _compute_recency(
    postings: Sequence[Dict],
    now_utc: datetime | None = None,
) -> Dict[str, int | None]:
    """Count dated postings from the last 30 days and report the newest age."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)

    ages_in_days: List[int] = []
    for posting in postings:
        raw_created = posting.get("created")
        if not raw_created:
            continue
        try:
            created = (
                raw_created
                if isinstance(raw_created, datetime)
                else datetime.fromisoformat(str(raw_created).replace("Z", "+00:00"))
            )
        except (TypeError, ValueError):
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        age_seconds = (now - created.astimezone(timezone.utc)).total_seconds()
        if age_seconds < 0:
            continue
        ages_in_days.append(int(age_seconds // 86_400))

    return {
        "dated_posting_count": len(ages_in_days),
        "postings_last_30_days": sum(age <= 30 for age in ages_in_days),
        "most_recent_posting_days_ago": min(ages_in_days) if ages_in_days else None,
    }


def percentile(values: Sequence[float], fraction: float) -> float:
    """Return a linear-interpolated percentile; no third-party numeric package is needed."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1 - weight) + ordered[upper] * weight)


def skill_frequency_analysis(
    skill_counts: Dict[str, int],
    posting_count: int,
    *,
    limit: int = 10,
) -> List[Dict[str, int | float | str]]:
    """Build the single rounded skill-frequency result shared by every report layer."""
    if posting_count <= 0:
        return []
    rows = []
    for skill_name, count in list(skill_counts.items())[:limit]:
        if not isinstance(count, int) or count <= 0 or count > posting_count:
            continue
        rows.append({
            "skill_name": str(skill_name),
            "posting_count": count,
            "percentage": round(count / posting_count * 100, 1),
        })
    return rows


def _confidence(count: int, high: int, medium: int) -> str:
    if count >= high:
        return "High"
    if count >= medium:
        return "Medium"
    return "Low"


def _confidence_reason(
    level: str,
    count: int,
    evidence: str,
    *,
    high: int,
    medium: int,
) -> str:
    threshold = (
        f"high confidence requires at least {high}"
        if level == "High"
        else f"medium confidence requires at least {medium}; high requires {high}"
        if level == "Medium"
        else f"medium confidence requires at least {medium}"
    )
    return f"{level} confidence is based on {count} {evidence}; {threshold}."


def compute_stats(
    postings: Iterable[Dict],
    target_currency_code: str,
    *,
    now_utc: datetime | None = None,
    default_source_currency: str | None = None,
) -> Dict:
    """Compute counts, salary, disclosure, employers, and recency in plain Python."""
    rows = list(postings)
    normalized: List[tuple[float, float]] = []
    for row in rows:
        result = normalize_salary(
            row,
            target_currency_code,
            default_source_currency=default_source_currency,
        )
        if result:
            normalized.append(result)

    midpoints = [(low + high) / 2.0 for low, high in normalized]
    disclosure = len(normalized) / len(rows) if rows else 0.0
    median = percentile(midpoints, 0.50)
    q1 = percentile(midpoints, 0.25)
    q3 = percentile(midpoints, 0.75)

    employer_counts: Counter[str] = Counter()
    for row in rows:
        company = row.get("company")
        name = company.get("display_name") if isinstance(company, dict) else ""
        if name:
            employer_counts[str(name)] += 1

    confidence = _confidence(
        len(rows), CONFIDENCE_HIGH_POSTINGS, CONFIDENCE_MEDIUM_POSTINGS
    )
    salary_confidence = _confidence(
        len(normalized),
        CONFIDENCE_HIGH_SALARY_DISCLOSURES,
        CONFIDENCE_MEDIUM_SALARY_DISCLOSURES,
    )
    recency_stats = _compute_recency(rows, now_utc)
    dated_count = int(recency_stats["dated_posting_count"] or 0)
    recency_confidence = _confidence(
        dated_count, CONFIDENCE_HIGH_POSTINGS, CONFIDENCE_MEDIUM_POSTINGS
    )
    return {
        "posting_count": len(rows),
        "salary_currency": target_currency_code,
        "median_annual": round(median, 2),
        "middle_50_low": round(q1, 2),
        "middle_50_high": round(q3, 2),
        "disclosed_salary_count": len(normalized),
        "disclosure_rate": round(disclosure, 4),
        "top_employers": employer_counts.most_common(10),
        "confidence": confidence,
        "confidence_reason": _confidence_reason(
            confidence, len(rows), "total postings",
            high=CONFIDENCE_HIGH_POSTINGS,
            medium=CONFIDENCE_MEDIUM_POSTINGS,
        ),
        "salary_confidence": salary_confidence,
        "salary_confidence_reason": _confidence_reason(
            salary_confidence, len(normalized), "valid salary disclosures",
            high=CONFIDENCE_HIGH_SALARY_DISCLOSURES,
            medium=CONFIDENCE_MEDIUM_SALARY_DISCLOSURES,
        ),
        "recency_confidence": recency_confidence,
        "recency_confidence_reason": _confidence_reason(
            recency_confidence, dated_count, "dated postings",
            high=CONFIDENCE_HIGH_POSTINGS,
            medium=CONFIDENCE_MEDIUM_POSTINGS,
        ),
        **recency_stats,
    }


def canonical_skill(raw: str) -> str:
    """Normalize a skill variant to a canonical name."""
    cleaned = re.sub(r"[\s\-_/]+", " ", raw.strip().lower())
    cleaned = cleaned.strip(". ")
    return CANONICAL_SKILLS.get(cleaned, raw.strip())


def merge_skill_batches(batch_skills: Iterable[Iterable[str]], postings: Iterable[Dict]) -> Dict[str, int]:
    """Count each canonical skill once per posting and merge batch results."""
    rows = list(postings)
    counts: Counter[str] = Counter()
    generic_terms = {"experience", "team", "teamwork", "team player", "years of experience"}
    batch_flat = [
        canonical_skill(skill)
        for batch in batch_skills
        for skill in batch
        if canonical_skill(skill).strip().lower() not in generic_terms
    ]
    reverse_aliases: Dict[str, set[str]] = {}
    for alias, canonical in CANONICAL_SKILLS.items():
        reverse_aliases.setdefault(canonical, set()).add(alias)

    display_names: Dict[str, str] = {}
    for posting in rows:
        text = " ".join(
            str(part)
            for part in (
                posting.get("title", ""),
                posting.get("description", ""),
            )
            if part
        ).lower()
        per_posting = set()
        for raw in batch_flat:
            canonical = canonical_skill(raw)
            identity = re.sub(r"\s+", " ", canonical).strip().casefold()
            display_names.setdefault(identity, canonical)
            aliases = reverse_aliases.get(canonical, {canonical.lower(), raw.lower()})
            if any(
                re.search(r"(?<!\w)" + re.escape(alias.lower()) + r"(?!\w)", text)
                for alias in aliases
            ):
                per_posting.add(identity)
        for identity in per_posting:
            counts[identity] += 1
    return {
        display_names[identity]: count
        for identity, count in counts.most_common(15)
    }

