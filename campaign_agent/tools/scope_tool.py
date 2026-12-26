"""#2 Campaign scope and placement eligibility tool."""

from __future__ import annotations

from pydantic import BaseModel

from campaign_agent.tools.data_loader import CaseBundle, CaseScope


class ScopeEvaluation(BaseModel):
    """Eligibility and spend-cap assessment for a single CaseScope."""

    scope_id: str
    is_case_scope: bool
    eligible: bool
    bookable: bool
    max_spend_usd: float | None = None
    region: str | None = None
    country: str
    platform: str
    channel: str
    audience: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    exclusion_reason: str | None = None


class ScopeEligibilityReport(BaseModel):
    """Full scope classification for a case."""

    case_id: str
    all_case_scopes: list[ScopeEvaluation]
    bookable_scope_ids: list[str]
    ineligible_scope_ids: list[str]
    zero_cap_scope_ids: list[str]
    referenced_scopes: list[ScopeEvaluation]


def _classify_scope(scope: CaseScope, is_case_scope: bool) -> ScopeEvaluation:
    eligible = bool(scope.eligible == 1) and is_case_scope
    cap = scope.max_spend_usd
    bookable = eligible and (cap is None or cap > 0.0)
    reason: str | None = None
    if not is_case_scope:
        reason = "External/peer reference scope (not part of case_scopes for this request)."
    elif scope.eligible != 1:
        reason = "Scope marked ineligible (eligible=0)."
    elif cap is not None and cap <= 0.0:
        reason = "Eligible scope has $0 remaining spend cap."

    return ScopeEvaluation(
        scope_id=scope.scope_id,
        is_case_scope=is_case_scope,
        eligible=eligible,
        bookable=bookable,
        max_spend_usd=cap,
        region=scope.region,
        country=scope.country,
        platform=scope.platform,
        channel=scope.channel,
        audience=scope.audience,
        device=scope.device,
        os=scope.os,
        language=scope.language,
        age_band=scope.age_band,
        exclusion_reason=reason,
    )


def evaluate_scopes(bundle: CaseBundle) -> ScopeEligibilityReport:
    """Classify all case scopes and referenced peer/archive scopes."""
    case_evals = [_classify_scope(s, is_case_scope=True) for s in bundle.scopes]
    ref_evals = [
        _classify_scope(s, is_case_scope=False)
        for s in sorted(bundle.referenced_scopes.values(), key=lambda x: x.scope_id)
    ]
    return ScopeEligibilityReport(
        case_id=bundle.request.case_id,
        all_case_scopes=case_evals,
        bookable_scope_ids=[e.scope_id for e in case_evals if e.bookable],
        ineligible_scope_ids=[e.scope_id for e in case_evals if not e.eligible],
        zero_cap_scope_ids=[e.scope_id for e in case_evals if e.eligible and not e.bookable],
        referenced_scopes=ref_evals,
    )
