"""#1 Brief retrieval tool for extracting structured campaign brief context."""

from __future__ import annotations

from pydantic import BaseModel

from campaign_agent.tools.data_loader import CaseBundle


class BriefSummary(BaseModel):
    """Structured summary of a campaign brief paired with request constraints."""

    campaign_id: str
    title: str
    file_name: str
    about: str
    primary_metric_desc: str
    qualifying_outcome_desc: str
    total_budget_desc: str
    testing_allowance_desc: str
    decision_deadline_desc: str
    request_as_of: str
    request_deadline: str
    request_budget_usd: float


def retrieve_brief(bundle: CaseBundle) -> BriefSummary:
    """Extract structured brief and request-level context from a CaseBundle."""
    b = bundle.brief
    req = bundle.request
    return BriefSummary(
        campaign_id=b.campaign_id,
        title=b.title,
        file_name=b.file_name,
        about=b.about,
        primary_metric_desc=b.primary_metric_desc,
        qualifying_outcome_desc=b.qualifying_outcome_desc,
        total_budget_desc=b.total_budget_desc,
        testing_allowance_desc=b.testing_allowance_desc,
        decision_deadline_desc=b.decision_deadline_desc,
        request_as_of=req.as_of,
        request_deadline=req.decision_deadline,
        request_budget_usd=req.budget_usd,
    )
