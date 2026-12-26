"""#5 A/B test comparison, arm pooling, confounder, and test-feasibility tool."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from campaign_agent.tools.data_loader import AbTestComparison, CaseBundle
from campaign_agent.tools.kpi_tool import check_secondary_limit
from campaign_agent.tools.performance_tool import (
    DeliveryPerformance,
    HistoricalPerformanceReport,
)


class ArmSummary(BaseModel):
    """Pooled performance summary for one A/B test arm."""

    arm_id: str
    ad_ids: list[str]
    delivery_ids: list[str]
    spend_usd: float
    qualifying_status: Literal["confirmed", "pending", "unavailable"]
    qualifying_outcomes: int | None = None
    primary_value: float | int | None = None
    secondary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_value_pct: float | None = None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    meets_limit: bool | None = None


class AbComparisonResult(BaseModel):
    """Structured analysis of a completed A/B test comparison."""

    comparison_id: str
    arms: list[ArmSummary]
    varied: list[str]
    held_fixed: list[str]
    is_clean_isolation: bool
    pooling_caveat: str | None = None
    finding: str

    def to_comparison_dict(self) -> dict[str, Any]:
        """Serialize to the output.csv comparisons_json analyzed entry format."""
        return {
            "status": "analyzed",
            "comparison_id": self.comparison_id,
            "arms": [a.arm_id for a in self.arms],
            "varied": self.varied,
            "held_fixed": self.held_fixed,
            "finding": self.finding,
        }


class TestFeasibilityResult(BaseModel):
    """Deterministic budget and timeline feasibility for a proposed 2-arm A/B test."""

    arm_media_cost_usd: float
    setup_fee_usd: float
    estimated_cost_usd: float
    available_for_test_usd: float
    budget_shortfall_usd: float
    fits_budget: bool
    delivery_days: int | None = None
    review_days: int | None = None
    result_date: str | None = None
    fits_deadline: bool | None = None


def evaluate_test_feasibility(
    arm_media_cost_usd: float,
    available_for_test_usd: float,
    setup_fee_usd: float = 0.0,
    num_arms: int = 2,
    start_date_str: str | None = None,
    required_recipients_per_arm: int | None = None,
    daily_capacity_per_arm: int | None = None,
    review_days: int | None = None,
    target_deadline_str: str | None = None,
) -> TestFeasibilityResult:
    """Compute test cost, budget headroom, and delivery+review result date deterministically."""
    est_cost = round(num_arms * arm_media_cost_usd + setup_fee_usd, 2)
    avail = round(available_for_test_usd, 2)
    fits_budget = avail + 1e-9 >= est_cost
    shortfall = round(max(0.0, est_cost - avail), 2)

    delivery_days: int | None = None
    result_date: str | None = None
    fits_deadline: bool | None = None

    if (
        start_date_str
        and required_recipients_per_arm is not None
        and daily_capacity_per_arm is not None
        and daily_capacity_per_arm > 0
        and review_days is not None
    ):
        delivery_days = math.ceil(required_recipients_per_arm / daily_capacity_per_arm)
        start_dt = date.fromisoformat(start_date_str)
        res_dt = start_dt + timedelta(days=delivery_days + review_days)
        result_date = res_dt.isoformat()
        if target_deadline_str:
            fits_deadline = res_dt <= date.fromisoformat(target_deadline_str)

    return TestFeasibilityResult(
        arm_media_cost_usd=arm_media_cost_usd,
        setup_fee_usd=setup_fee_usd,
        estimated_cost_usd=est_cost,
        available_for_test_usd=avail,
        budget_shortfall_usd=shortfall,
        fits_budget=fits_budget,
        delivery_days=delivery_days,
        review_days=review_days,
        result_date=result_date,
        fits_deadline=fits_deadline,
    )


def _summarize_arm(
    arm_id: str,
    delivery_ids: list[str],
    perf_by_id: dict[str, DeliveryPerformance],
    bundle: CaseBundle,
) -> ArmSummary:
    req = bundle.request
    perfs = [perf_by_id[did] for did in delivery_ids if did in perf_by_id]
    spend = round(sum(p.spend_usd for p in perfs), 2)
    ad_ids = list(dict.fromkeys(p.ad_id for p in perfs))

    if perfs and all(p.qualifying_status == "confirmed" and p.qualifying_outcomes is not None for p in perfs):
        q_status: Literal["confirmed", "pending", "unavailable"] = "confirmed"
        q_out: int | None = sum(p.qualifying_outcomes for p in perfs if p.qualifying_outcomes is not None)
        if req.objective == "cost_per_outcome":
            primary_val: float | int | None = round(spend / q_out, 2) if (q_out and q_out > 0) else None
        elif req.objective == "max_confirmed_outcomes":
            primary_val = q_out
        else:
            val = req.outcome_value_usd
            inc = req.incentive_cost_usd or 0.0
            primary_val = round(q_out * (val - inc) - spend, 2) if (val is not None and q_out is not None) else None
    elif any(p.qualifying_status == "pending" for p in perfs):
        q_status = "pending"
        q_out = None
        primary_val = None
    else:
        q_status = "unavailable"
        q_out = None
        primary_val = None

    if perfs and all(
        p.secondary_status == "confirmed"
        and p.secondary_numerator is not None
        and p.secondary_denominator is not None
        for p in perfs
    ):
        num = sum(p.secondary_numerator for p in perfs if p.secondary_numerator is not None)
        den = sum(p.secondary_denominator for p in perfs if p.secondary_denominator is not None)
        if den > 0:
            s_status: Literal["confirmed", "pending", "unavailable"] = "confirmed"
            s_pct, meets = check_secondary_limit(num, den, req.secondary_operator, req.secondary_limit_pct)
        else:
            s_status = "unavailable"
            s_pct, meets = None, None
    elif any(p.secondary_status == "pending" for p in perfs):
        s_status = "pending"
        num, den, s_pct, meets = None, None, None, None
    else:
        s_status = "unavailable"
        num, den, s_pct, meets = None, None, None, None

    return ArmSummary(
        arm_id=arm_id,
        ad_ids=ad_ids,
        delivery_ids=delivery_ids,
        spend_usd=spend,
        qualifying_status=q_status,
        qualifying_outcomes=q_out,
        primary_value=primary_val,
        secondary_status=s_status,
        secondary_value_pct=s_pct,
        secondary_numerator=num,
        secondary_denominator=den,
        meets_limit=meets,
    )


def _detect_pooling_caveat(comp: AbTestComparison) -> str | None:
    text = " ".join(r.assignment_method.lower() for r in comp.rows)
    caveat_markers = (
        "no cross-list receipt",
        "repeat shoppers",
        "not deduplicated",
        "still open at the booking cutoff",
    )
    for marker in caveat_markers:
        if marker in text:
            return f"Audit caveat detected ({marker}); inspect constituent deliveries before pooling."
    return None


def _build_finding(arms: list[ArmSummary], caveat: str | None, operator: str, limit_pct: float) -> str:
    parts: list[str] = []
    for a in arms:
        if a.qualifying_status == "confirmed":
            p_desc = f"{a.qualifying_outcomes} outcomes on ${a.spend_usd:g} spend (primary={a.primary_value})"
        else:
            p_desc = f"primary outcomes {a.qualifying_status} on ${a.spend_usd:g} spend"
        if a.secondary_status == "confirmed":
            limit_str = "meets" if a.meets_limit else "misses"
            s_desc = (
                f"secondary {a.secondary_value_pct}% ({a.secondary_numerator}/{a.secondary_denominator}, "
                f"{limit_str} {operator} {limit_pct}%)"
            )
        else:
            s_desc = f"secondary {a.secondary_status}"
        parts.append(f"{a.arm_id} ({','.join(a.ad_ids)}; deliveries {','.join(a.delivery_ids)}): {p_desc}, {s_desc}.")
    if caveat:
        parts.append(caveat)
    return " ".join(parts)


def analyze_ab_tests(
    bundle: CaseBundle,
    perf: HistoricalPerformanceReport,
) -> list[AbComparisonResult]:
    """Analyze all completed/active A/B comparisons visible by as_of."""
    perf_by_id = {
        dp.delivery_id: dp
        for dp in (perf.case_deliveries + perf.referenced_deliveries)
    }
    results: list[AbComparisonResult] = []
    req = bundle.request

    for cid, comp in sorted(bundle.ab_tests.items()):
        arms = [
            _summarize_arm(arm_id, [r.delivery_id for r in rows], perf_by_id, bundle)
            for arm_id, rows in sorted(comp.arms.items())
        ]
        varied = list(dict.fromkeys(r.changed_element for r in comp.rows if r.changed_element))
        held_fixed = list(dict.fromkeys(r.held_fixed for r in comp.rows if r.held_fixed))
        caveat = _detect_pooling_caveat(comp)
        combined_text = " ".join(varied).lower()
        is_clean = not ("both " in combined_text and " and " in combined_text) and caveat is None
        finding = _build_finding(arms, caveat, req.secondary_operator, req.secondary_limit_pct)

        results.append(
            AbComparisonResult(
                comparison_id=cid,
                arms=arms,
                varied=varied,
                held_fixed=held_fixed,
                is_clean_isolation=is_clean,
                pooling_caveat=caveat,
                finding=finding,
            )
        )
    return results
