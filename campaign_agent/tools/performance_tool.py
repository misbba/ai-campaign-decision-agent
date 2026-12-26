"""#3 Historical performance analysis tool across deliveries, outcomes, funnel, and video segments."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from campaign_agent.tools.data_loader import (
    CaseBundle,
    DeliveryRecord,
    ResolvedOutcomeReport,
    ResolvedSecondaryReport,
    VideoSegmentMetric,
)


class DeliveryPerformance(BaseModel):
    """Resolved performance snapshot for a single delivery_id as of the request cutoff."""

    delivery_id: str
    scope_id: str
    ad_id: str
    ad_source: Literal["campaign", "peer"]
    delivery_date: str
    is_case_scope: bool
    is_eligible_scope: bool
    spend_usd: float
    impressions: int
    clicks: int
    ctr_pct: float | None = None
    interactions: int | None = None
    video_starts: int | None = None
    qualifying_event: str
    qualifying_status: Literal["confirmed", "pending", "unavailable"]
    qualifying_outcomes: int | None = None
    outcome_report_id: str | None = None
    outcome_measurement_def: str | None = None
    funnel_events: dict[str, int | None] = Field(default_factory=dict)
    secondary_metric: str
    secondary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_value_pct: float | None = None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_report_id: str | None = None
    secondary_settles_on: str | None = None
    extra_secondary_metrics: list[ResolvedSecondaryReport] = Field(default_factory=list)
    video_segments: list[VideoSegmentMetric] = Field(default_factory=list)


class PlacementPerformance(BaseModel):
    """Aggregated performance for a unique (scope_id, ad_id) pair within case scopes."""

    scope_id: str
    ad_id: str
    is_eligible_scope: bool
    delivery_ids: list[str]
    spend_usd: float
    impressions: int
    clicks: int
    qualifying_status: Literal["confirmed", "pending", "unavailable"]
    qualifying_outcomes: int | None = None
    secondary_status: Literal["confirmed", "pending", "unavailable"]
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_value_pct: float | None = None
    secondary_rate_exact: float | None = None
    secondary_settles_on: str | None = None
    source_report_ids: list[str] = Field(default_factory=list)


class HistoricalPerformanceReport(BaseModel):
    """Structured historical performance across case, referenced, and peer deliveries."""

    case_id: str
    as_of: str
    case_deliveries: list[DeliveryPerformance]
    referenced_deliveries: list[DeliveryPerformance]
    peer_deliveries: list[DeliveryPerformance]
    placements: list[PlacementPerformance]


def _summarize_delivery(
    d: DeliveryRecord,
    bundle: CaseBundle,
    is_case_scope: bool,
    scope_eligibility: dict[str, bool],
) -> DeliveryPerformance:
    req = bundle.request
    ad = bundle.ads.get(d.ad_id)
    ad_source: Literal["campaign", "peer"] = ad.ad_source if ad else "campaign"
    ctr = round((d.clicks * 100.0) / d.impressions, 2) if d.impressions > 0 else None

    out_reports: list[ResolvedOutcomeReport] = bundle.outcome_reports.get(d.delivery_id, [])
    target_out = next((r for r in out_reports if r.event == req.success_event), None)
    funnel_map = {r.event: r.count for r in out_reports if r.stage == "funnel"}

    sec_reports: list[ResolvedSecondaryReport] = bundle.secondary_reports.get(d.delivery_id, [])
    target_sec = next((r for r in sec_reports if r.metric == req.secondary_metric), None)
    extra_secs = [r for r in sec_reports if r.metric != req.secondary_metric]

    return DeliveryPerformance(
        delivery_id=d.delivery_id,
        scope_id=d.scope_id,
        ad_id=d.ad_id,
        ad_source=ad_source,
        delivery_date=d.delivery_date,
        is_case_scope=is_case_scope,
        is_eligible_scope=scope_eligibility.get(d.scope_id, False),
        spend_usd=d.spend_usd,
        impressions=d.impressions,
        clicks=d.clicks,
        ctr_pct=ctr,
        interactions=d.interactions,
        video_starts=d.video_starts,
        qualifying_event=req.success_event,
        qualifying_status=target_out.status if target_out else "unavailable",
        qualifying_outcomes=target_out.count if target_out else None,
        outcome_report_id=target_out.latest.report_id if target_out else None,
        outcome_measurement_def=target_out.latest.measurement_definition if target_out else None,
        funnel_events=funnel_map,
        secondary_metric=req.secondary_metric,
        secondary_status=target_sec.status if target_sec else "unavailable",
        secondary_value_pct=target_sec.value_pct if target_sec else None,
        secondary_numerator=target_sec.numerator if target_sec else None,
        secondary_denominator=target_sec.denominator if target_sec else None,
        secondary_report_id=target_sec.latest.report_id if target_sec else None,
        secondary_settles_on=target_sec.latest.settles_on if target_sec else None,
        extra_secondary_metrics=extra_secs,
        video_segments=bundle.video_segments.get(d.delivery_id, []),
    )


def _aggregate_placement(
    scope_id: str,
    ad_id: str,
    items: list[DeliveryPerformance],
) -> PlacementPerformance:
    spend = round(sum(x.spend_usd for x in items), 2)
    imps = sum(x.impressions for x in items)
    clicks = sum(x.clicks for x in items)

    if all(x.qualifying_status == "confirmed" and x.qualifying_outcomes is not None for x in items):
        q_status: Literal["confirmed", "pending", "unavailable"] = "confirmed"
        q_count: int | None = sum(x.qualifying_outcomes for x in items if x.qualifying_outcomes is not None)
    elif any(x.qualifying_status == "pending" for x in items):
        q_status = "pending"
        q_count = None
    else:
        q_status = "unavailable"
        q_count = None

    if all(
        x.secondary_status == "confirmed"
        and x.secondary_numerator is not None
        and x.secondary_denominator is not None
        for x in items
    ):
        num = sum(x.secondary_numerator for x in items if x.secondary_numerator is not None)
        den = sum(x.secondary_denominator for x in items if x.secondary_denominator is not None)
        if den > 0:
            s_status: Literal["confirmed", "pending", "unavailable"] = "confirmed"
            rate_exact: float | None = num / den
            val_pct: float | None = round(rate_exact * 100.0, 2)
        else:
            s_status = "unavailable"
            rate_exact = None
            val_pct = None
    elif any(x.secondary_status == "pending" for x in items):
        s_status = "pending"
        num = None
        den = sum(x.secondary_denominator for x in items if x.secondary_denominator is not None) or None
        rate_exact = None
        val_pct = None
    else:
        s_status = "unavailable"
        num = None
        den = None
        rate_exact = None
        val_pct = None

    settles = next((x.secondary_settles_on for x in items if x.secondary_settles_on), None)
    report_ids: list[str] = []
    for x in items:
        if x.outcome_report_id:
            report_ids.append(x.outcome_report_id)
        if x.secondary_report_id:
            report_ids.append(x.secondary_report_id)

    return PlacementPerformance(
        scope_id=scope_id,
        ad_id=ad_id,
        is_eligible_scope=items[0].is_eligible_scope,
        delivery_ids=[x.delivery_id for x in items],
        spend_usd=spend,
        impressions=imps,
        clicks=clicks,
        qualifying_status=q_status,
        qualifying_outcomes=q_count,
        secondary_status=s_status,
        secondary_numerator=num,
        secondary_denominator=den,
        secondary_value_pct=val_pct,
        secondary_rate_exact=rate_exact,
        secondary_settles_on=settles,
        source_report_ids=report_ids,
    )


def analyze_historical_performance(bundle: CaseBundle) -> HistoricalPerformanceReport:
    """Summarize all deliveries and aggregate per-(scope_id, ad_id) placement performance."""
    scope_elig = {s.scope_id: (s.eligible == 1) for s in bundle.scopes}
    case_perfs = [_summarize_delivery(d, bundle, True, scope_elig) for d in bundle.deliveries]
    ref_perfs = [_summarize_delivery(d, bundle, False, scope_elig) for d in bundle.referenced_deliveries]
    peer_perfs = [_summarize_delivery(d, bundle, False, scope_elig) for d in bundle.peer_deliveries]

    grouped: dict[tuple[str, str], list[DeliveryPerformance]] = {}
    for dp in case_perfs:
        grouped.setdefault((dp.scope_id, dp.ad_id), []).append(dp)

    placements = [
        _aggregate_placement(sid, aid, items)
        for (sid, aid), items in sorted(grouped.items())
    ]

    return HistoricalPerformanceReport(
        case_id=bundle.request.case_id,
        as_of=bundle.request.as_of,
        case_deliveries=case_perfs,
        referenced_deliveries=ref_perfs,
        peer_deliveries=peer_perfs,
        placements=placements,
    )
