"""Pydantic output contracts for the market brief.

Pydantic validation is a data boundary: the LLM may write prose, but it may not invent
numbers or an unapproved hiring-outlook label.  Computed figures remain separate and are
checked before the brief reaches the renderer.
"""

from typing import Dict, List, Literal

from pydantic import BaseModel, Field, computed_field, model_validator


class Insight(BaseModel):
    """One evidence-backed market finding."""

    finding: str = Field(..., min_length=10)
    confidence: Literal["High", "Medium", "Low"]
    posting_count: int = Field(..., ge=0)
    confidence_reason: str = ""

    @model_validator(mode="after")
    def explain_confidence(self):
        if not self.confidence_reason:
            self.confidence_reason = (
                f"{self.confidence} confidence is based on "
                f"{self.posting_count} supporting postings."
            )
        return self

    @computed_field
    @property
    def confidence_level(self) -> Literal["High", "Medium", "Low"]:
        return self.confidence

    @computed_field
    @property
    def supporting_posting_count(self) -> int:
        return self.posting_count


class SkillAnalysis(BaseModel):
    """Frequency for one skill, calculated once against the full posting sample."""

    skill_name: str = Field(..., min_length=1)
    posting_count: int = Field(..., ge=0)
    percentage: float = Field(..., ge=0, le=100)


class MarketDemand(BaseModel):
    """Structured market-size evidence used across all report formats."""

    posting_count: int = Field(default=0, ge=0)
    top_employers: List[str] = Field(default_factory=list)


class RecentHiringActivity(BaseModel):
    """Structured date coverage and recent posting counts."""

    dated_posting_count: int = Field(default=0, ge=0)
    postings_last_30_days: int = Field(default=0, ge=0)
    most_recent_posting_days_ago: int | None = Field(default=None, ge=0)


class SalaryStatistics(BaseModel):
    """Valid disclosed salary statistics normalized to annual target-currency values."""

    salary_currency: str = "USD"
    salary_period: str = "annual"
    median_annual: float = Field(default=0, ge=0)
    middle_50_low: float = Field(default=0, ge=0)
    middle_50_high: float = Field(default=0, ge=0)
    disclosed_salary_count: int = Field(default=0, ge=0)
    disclosure_rate: float = Field(default=0, ge=0, le=1)


class Recommendation(BaseModel):
    """Actionable hiring recommendation for the job description."""

    job_title: str = Field(..., min_length=2)
    salary_band: str = Field(..., min_length=2)
    top_skills: List[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    """The sole hiring-outlook label and a plain-language reason."""

    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(..., min_length=10)


class RunNotes(BaseModel):
    """Traceability for human decisions and the computed evidence set."""

    questions: List[str] = Field(default_factory=list)
    answers: Dict[str, str] = Field(default_factory=dict)
    postings_analyzed: int = Field(..., ge=0)
    assumptions: List[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Complete JSON schema returned by structured LLM generation."""

    summary: str = Field(..., min_length=20)
    insights: List[Insight] = Field(default_factory=list)
    market_demand: MarketDemand = Field(default_factory=MarketDemand)
    recent_hiring_activity: RecentHiringActivity = Field(default_factory=RecentHiringActivity)
    salary_statistics: SalaryStatistics = Field(default_factory=SalaryStatistics)
    skills_analysis: List[SkillAnalysis] = Field(default_factory=list)
    recommendations: List[Recommendation] = Field(default_factory=list)
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


class ExtractedSkills(BaseModel):
    """Small structured result for one bounded posting-extraction batch."""

    skills: List[str] = Field(default_factory=list)



class NarrativeSchema(BaseModel):
    """Minimal narrative schema filled by the LLM; all numbers are built in Python."""

    summary: str = Field(..., min_length=20)
    outlook_reason: str = Field(..., min_length=10)
