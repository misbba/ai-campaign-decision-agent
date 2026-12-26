"""#4 Primary and secondary KPI calculation tool with deterministic guardrails."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel

from campaign_agent.tools.data_loader import CaseBundle
from campaign_agent.tools.performance_tool import (
    HistoricalPerformanceReport,
    PlacementPerformance,
)


class PrimaryKPI(BaseModel):
    """Calculated primary objective KPI."""

    name: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    value: float | int | None = None
    unit: Literal["USD", "count"]
    status: Literal["confirmed", "pending", "unavailable"]


class SecondaryKPI(BaseModel):
    """Calculated secondary guardrail KPI and threshold check."""

    name: str
    value: float | None = None
    unit: Literal["percent"] = "percent"
    status: Literal["confirmed", "pending", "unavailable"]
    operator: Literal["<=", ">="]
    limit: float
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None


class PlacementKPI(BaseModel):
    """Combined primary and secondary KPI record for one (scope_id, ad_id) placement."""

    ad_variant_id: str
    scope_id: str
    is_eligible_scope: bool
    delivery_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None = None
    primary: PrimaryKPI
    secondary: SecondaryKPI
    outcomes_per_dollar: float | None = None
    net_value_per_dollar: float | None = None

    def to_decision_metric_dict(self, include_counts: bool = True) -> dict[str, Any]:
        """Serialize to the output.csv decision_metrics_json item format."""
        out: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
        }
        if include_counts:
            out["spend_usd"] = self.spend_usd
            out["qualifying_outcomes"] = self.qualifying_outcomes
        out["primary"] = self.primary.model_dump()
        sec = self.secondary.model_dump(exclude_none=False)
        if not include_counts:
            sec.pop("numerator", None)
            sec.pop("denominator", None)
        out["secondary"] = sec
        return out


def check_secondary_limit(
    numerator: int,
    denominator: int,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> tuple[float, bool]:
    """Compute exact percentage and check limit without premature rounding errors."""
    if denominator <= 0:
        raise ValueError("denominator must be > 0")
    exact_pct = (numerator * 100.0) / denominator
    rounded_pct = round(exact_pct, 2)
    if operator == "<=":
        meets = exact_pct <= limit_pct + 1e-12
    else:
        meets = exact_pct >= limit_pct - 1e-12
    return rounded_pct, meets


def simulate_secondary_delta(
    numerator: int,
    denominator: int,
    operator: Literal["<=", ">="],
    limit_pct: float,
    delta_numerator: int = 0,
    delta_denominator: int = 0,
) -> dict[str, Any]:
    """Stress-test a reviewed cohort under +/- count changes (e.g. +1 return, -1 pass)."""
    new_num = numerator + delta_numerator
    new_den = denominator + delta_denominator
    if new_den <= 0 or new_num < 0 or new_num > new_den:
        return {"valid": False, "value_pct": None, "meets_limit": None}
    pct, meets = check_secondary_limit(new_num, new_den, operator, limit_pct)
    return {
        "valid": True,
        "numerator": new_num,
        "denominator": new_den,
        "value_pct": pct,
        "meets_limit": meets,
    }


def max_tolerable_numerator(
    denominator: int,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> int:
    """Return the maximum (<=) or minimum (>=) integer numerator satisfying limit_pct."""
    if denominator <= 0:
        return 0
    if operator == "<=":
        return math.floor((limit_pct / 100.0) * denominator + 1e-12)
    return math.ceil((limit_pct / 100.0) * denominator - 1e-12)


def project_block_outcomes(
    block_budget_usd: float,
    historical_spend_usd: float,
    historical_outcomes: int,
) -> int:
    """Project whole qualifying outcomes for a fixed-price block (floor rounding)."""
    if historical_spend_usd <= 0 or block_budget_usd <= 0 or historical_outcomes <= 0:
        return 0
    return math.floor((block_budget_usd / historical_spend_usd) * historical_outcomes + 1e-12)


def compute_placement_kpis(
    bundle: CaseBundle,
    perf: HistoricalPerformanceReport,
    ad_contribution_overrides: dict[str, float] | None = None,
) -> list[PlacementKPI]:
    """Compute primary and secondary KPIs for every placement in HistoricalPerformanceReport."""
    req = bundle.request
    overrides = ad_contribution_overrides or {}
    kpis: list[PlacementKPI] = []

    for p in perf.placements:
        primary = _compute_primary_kpi(
            p=p,
            objective=req.objective,
            outcome_value_usd=overrides.get(p.ad_id, req.outcome_value_usd),
            incentive_cost_usd=req.incentive_cost_usd or 0.0,
        )
        secondary = _compute_secondary_kpi(
            p=p,
            metric_name=req.secondary_metric,
            operator=req.secondary_operator,
            limit_pct=req.secondary_limit_pct,
        )

        opd: float | None = None
        if p.qualifying_status == "confirmed" and p.qualifying_outcomes is not None and p.spend_usd > 0:
            opd = p.qualifying_outcomes / p.spend_usd

        nv_pd: float | None = None
        if primary.name == "net_value" and primary.status == "confirmed" and primary.value is not None and p.spend_usd > 0:
            nv_pd = float(primary.value) / p.spend_usd

        kpis.append(
            PlacementKPI(
                ad_variant_id=p.ad_id,
                scope_id=p.scope_id,
                is_eligible_scope=p.is_eligible_scope,
                delivery_ids=p.delivery_ids,
                spend_usd=p.spend_usd,
                qualifying_outcomes=p.qualifying_outcomes,
                primary=primary,
                secondary=secondary,
                outcomes_per_dollar=opd,
                net_value_per_dollar=nv_pd,
            )
        )
    return kpis


def _compute_primary_kpi(
    p: PlacementPerformance,
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"],
    outcome_value_usd: float | None,
    incentive_cost_usd: float,
) -> PrimaryKPI:
    unit: Literal["USD", "count"] = "count" if objective == "max_confirmed_outcomes" else "USD"
    if p.qualifying_status != "confirmed" or p.qualifying_outcomes is None:
        return PrimaryKPI(name=objective, value=None, unit=unit, status=p.qualifying_status)

    outcomes = p.qualifying_outcomes
    if objective == "cost_per_outcome":
        if outcomes <= 0:
            return PrimaryKPI(name=objective, value=None, unit="USD", status="unavailable")
        return PrimaryKPI(
            name=objective,
            value=round(p.spend_usd / outcomes, 2),
            unit="USD",
            status="confirmed",
        )
    if objective == "max_confirmed_outcomes":
        return PrimaryKPI(
            name=objective,
            value=outcomes,
            unit="count",
            status="confirmed",
        )
    # net_value
    if outcome_value_usd is None:
        return PrimaryKPI(name=objective, value=None, unit="USD", status="unavailable")
    net_val = round(outcomes * (outcome_value_usd - incentive_cost_usd) - p.spend_usd, 2)
    return PrimaryKPI(name=objective, value=net_val, unit="USD", status="confirmed")


def _compute_secondary_kpi(
    p: PlacementPerformance,
    metric_name: str,
    operator: Literal["<=", ">="],
    limit_pct: float,
) -> SecondaryKPI:
    if (
        p.secondary_status != "confirmed"
        or p.secondary_numerator is None
        or p.secondary_denominator is None
        or p.secondary_denominator <= 0
    ):
        return SecondaryKPI(
            name=metric_name,
            value=None,
            status=p.secondary_status,
            operator=operator,
            limit=limit_pct,
            meets_limit=None,
            numerator=p.secondary_numerator,
            denominator=p.secondary_denominator,
        )

    pct, meets = check_secondary_limit(
        p.secondary_numerator,
        p.secondary_denominator,
        operator,
        limit_pct,
    )
    return SecondaryKPI(
        name=metric_name,
        value=pct,
        status="confirmed",
        operator=operator,
        limit=limit_pct,
        meets_limit=meets,
        numerator=p.secondary_numerator,
        denominator=p.secondary_denominator,
    )
