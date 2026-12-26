"""#10 Recommendation generation interface orchestrating deterministic tools and optional Gemini."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

from campaign_agent.gemini_client import GeminiClient
from campaign_agent.tools.ab_test_tool import (
    AbComparisonResult,
    analyze_ab_tests,
    evaluate_test_feasibility,
)
from campaign_agent.tools.allocator_tool import (
    AllocationPlan,
    ParsedQuestionConstraints,
    parse_ad_limit_rules,
    parse_question_constraints,
    validate_and_allocate,
)
from campaign_agent.tools.brief_tool import BriefSummary, retrieve_brief
from campaign_agent.tools.data_loader import CaseBundle, DatasetRepository
from campaign_agent.tools.kpi_tool import PlacementKPI, compute_placement_kpis
from campaign_agent.tools.media_tool import (
    MediaInspectionReport,
    format_ms_range,
    inspect_ad_media,
)
from campaign_agent.tools.performance_tool import (
    HistoricalPerformanceReport,
    analyze_historical_performance,
)
from campaign_agent.tools.scope_tool import ScopeEligibilityReport, evaluate_scopes
from campaign_agent.tools.trace_tool import (
    CaseTrace,
    EvidenceRegistry,
    TraceStep,
    build_trace,
)


class CreativeRecommendationItem(BaseModel):
    """Single item in creative_recommendations_json."""

    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize omitting unset optional keys cleanly."""
        return self.model_dump(exclude_none=True)


class CampaignPlanOutput(BaseModel):
    """Complete output.csv row payload plus associated CaseTrace."""

    case_id: str
    allocations_json: list[dict[str, Any]]
    unallocated_budget_usd: float | int
    decision_metrics_json: list[dict[str, Any]]
    creative_recommendations_json: list[dict[str, Any]]
    comparisons_json: list[dict[str, Any]]
    evidence_refs_json: list[dict[str, str]]
    rationale: str
    trace: CaseTrace

    def to_csv_row(self) -> dict[str, str]:
        """Format into compact single-line JSON strings matching output.csv contract."""
        unalloc: int | float = (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd).is_integer()
            else round(float(self.unallocated_budget_usd), 2)
        )
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(self.allocations_json, ensure_ascii=False, separators=(",", ":")),
            "unallocated_budget_usd": str(unalloc),
            "decision_metrics_json": json.dumps(self.decision_metrics_json, ensure_ascii=False, separators=(",", ":")),
            "creative_recommendations_json": json.dumps(
                self.creative_recommendations_json, ensure_ascii=False, separators=(",", ":")
            ),
            "comparisons_json": json.dumps(self.comparisons_json, ensure_ascii=False, separators=(",", ":")),
            "evidence_refs_json": json.dumps(self.evidence_refs_json, ensure_ascii=False, separators=(",", ":")),
            "rationale": self.rationale,
        }


class CampaignPlannerAgent:
    """Neuro-symbolic recommendation generator: deterministic tools + optional Gemini synthesis."""

    def __init__(
        self,
        repo: DatasetRepository | None = None,
        gemini_client: GeminiClient | None = None,
        use_llm: bool = True,
    ) -> None:
        self.repo = repo
        self.gemini = gemini_client or GeminiClient()
        self.use_llm = use_llm and self.gemini.is_available
        self._media_cache: dict[tuple[str, tuple[tuple[int, int], ...], float | None], MediaInspectionReport] = {}

    def plan_case(self, bundle: CaseBundle, inspect_media: bool = True) -> CampaignPlanOutput:
        """Run all deterministic tools and optional Gemini synthesis on a CaseBundle."""
        req = bundle.request
        steps: list[TraceStep] = []
        ev = EvidenceRegistry(bundle)
        ev.add(
            req.case_id,
            f"Objective {req.objective} for {req.success_event}; budget ${req.budget_usd:g}; "
            f"cutoff {req.as_of}; guardrail {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%.",
        )

        # 1. Brief
        brief: BriefSummary = retrieve_brief(bundle)
        steps.append(
            TraceStep(
                step="brief",
                summary=f"Loaded brief {brief.file_name}",
                data={"campaign_id": brief.campaign_id, "deadline": brief.request_deadline},
            )
        )

        # 2. Scopes
        scope_rep: ScopeEligibilityReport = evaluate_scopes(bundle)
        for sc in scope_rep.all_case_scopes:
            if sc.eligible:
                cap_str = f"${sc.max_spend_usd:g}" if sc.max_spend_usd is not None else "uncapped"
                ev.add_if_valid(sc.scope_id, f"Eligible placement in {sc.region or sc.country}. Spend cap {cap_str}.")
        steps.append(
            TraceStep(
                step="scopes",
                summary=f"Bookable scopes: {scope_rep.bookable_scope_ids}; excluded: {scope_rep.ineligible_scope_ids + scope_rep.zero_cap_scope_ids}",
            )
        )

        # 3. Historical performance
        perf: HistoricalPerformanceReport = analyze_historical_performance(bundle)
        for dp in perf.case_deliveries:
            if not dp.is_eligible_scope:
                continue
            ev.add_if_valid(
                dp.delivery_id,
                f"{dp.ad_id} ran in {dp.scope_id} on {dp.delivery_date} and spent ${dp.spend_usd:g}.",
            )
            ev.add_if_valid(
                dp.outcome_report_id,
                f"Outcome report for {dp.ad_id} ({dp.qualifying_status}: {dp.qualifying_outcomes}).",
            )
            ev.add_if_valid(
                dp.secondary_report_id,
                (
                    f"{dp.secondary_metric} was {dp.secondary_numerator} of {dp.secondary_denominator}."
                    if dp.secondary_status == "confirmed"
                    else f"{dp.secondary_metric} is {dp.secondary_status} (expected {dp.secondary_settles_on})."
                ),
            )
            for extra in dp.extra_secondary_metrics:
                ev.add_if_valid(
                    extra.latest.report_id,
                    f"Additional audit metric {extra.metric}: {extra.numerator}/{extra.denominator} ({extra.status}).",
                )
        for pd in perf.referenced_deliveries + perf.peer_deliveries:
            ev.add_if_valid(pd.delivery_id, f"Reference/peer delivery {pd.ad_id} spent ${pd.spend_usd:g} on {pd.delivery_date}.")
        steps.append(
            TraceStep(
                step="performance",
                summary=f"Analyzed {len(perf.case_deliveries)} case deliveries, {len(perf.referenced_deliveries)} referenced, {len(perf.peer_deliveries)} peer deliveries.",
            )
        )

        # 4. KPIs & active ad_limits rules
        q_cons: ParsedQuestionConstraints = parse_question_constraints(req.question)
        per_ad_contribs: dict[str, float] = dict(q_cons.per_ad_contributions)
        parsed_limits_list = []
        crop_by_ad: dict[str, float] = {}
        for rlim in bundle.ad_limits.values():
            if rlim.active:
                parsed = parse_ad_limit_rules(rlim.active)
                parsed_limits_list.append(parsed)
                if parsed.contribution_per_outcome_usd is not None:
                    per_ad_contribs[rlim.ad_id] = parsed.contribution_per_outcome_usd
                if parsed.crop_top_pct is not None:
                    crop_by_ad[rlim.ad_id] = parsed.crop_top_pct
                ev.add_if_valid(rlim.active.limit_id, rlim.active.reason)
        kpis: list[PlacementKPI] = compute_placement_kpis(bundle, perf, ad_contribution_overrides=per_ad_contribs)
        steps.append(TraceStep(step="kpis", summary=f"Computed KPIs for {len(kpis)} placement pairs."))

        # 5. A/B tests
        ab_results: list[AbComparisonResult] = analyze_ab_tests(bundle, perf)
        for ab in ab_results:
            ev.add_if_valid(ab.comparison_id, ab.finding)
        steps.append(TraceStep(step="ab_tests", summary=f"Analyzed {len(ab_results)} A/B comparisons."))

        # 6 & 7. Media inspection (deterministic Pillow/OpenCV)
        media_reports: dict[str, MediaInspectionReport] = {}
        if inspect_media:
            seen_ads = {p.ad_variant_id for p in kpis} | set(bundle.ads.keys())
            for aid in sorted(seen_ads):
                ad = bundle.ads.get(aid)
                if ad is None:
                    continue
                segs = next((s for d in perf.case_deliveries if d.ad_id == aid and (s := d.video_segments)), None)
                seg_key = tuple((s.segment_start_ms, s.segment_end_ms) for s in segs) if segs else ()
                crop_pct = crop_by_ad.get(aid)
                cache_key = (aid, seg_key, crop_pct)
                if cache_key not in self._media_cache:
                    self._media_cache[cache_key] = inspect_ad_media(
                        ad,
                        video_segments=segs,
                        extract_frames=(ad.media_kind == "video"),
                        encode_jpeg=False,
                        crop_top_pct=crop_pct,
                    )
                media_reports[aid] = self._media_cache[cache_key]
        steps.append(TraceStep(step="media", summary=f"Inspected {len(media_reports)} ad creatives."))

        # 8. Deterministic allocation & validation
        excluded_ad_scopes: dict[tuple[str, str], str] = {}
        if "require zero live-mode misroutes" in req.question.lower():
            for dp in perf.case_deliveries:
                for extra in dp.extra_secondary_metrics:
                    if extra.metric == "live_mode_misrouting_rate" and (
                        extra.status != "confirmed" or (extra.numerator or 0) > 0
                    ):
                        excluded_ad_scopes[(dp.scope_id, dp.ad_id)] = (
                            f"Failed live_mode_misrouting_rate zero-misroute audit ({extra.numerator}/{extra.denominator})."
                        )
        plan: AllocationPlan = validate_and_allocate(
            bundle,
            kpis,
            excluded_ad_scopes=excluded_ad_scopes,
            per_ad_contributions=per_ad_contribs,
        )
        steps.append(
            TraceStep(
                step="allocation",
                summary=f"Funded {len(plan.allocations)} placements; unallocated=${plan.unallocated_budget_usd:g}; valid={plan.validation.is_valid}",
                data={"rejected": [r.model_dump() for r in plan.rejected_candidates]},
            )
        )

        # 9. Creative recommendations & proposed comparisons
        creative_recs, proposed_comparisons = _build_creative_and_test_proposals(
            bundle=bundle,
            scope_rep=scope_rep,
            perf=perf,
            kpis=kpis,
            ab_results=ab_results,
            plan=plan,
            q_cons=q_cons,
            parsed_limits=parsed_limits_list,
            media_reports=media_reports,
            ev=ev,
        )
        comparisons_out = [ab.to_comparison_dict() for ab in ab_results] + proposed_comparisons

        # Filter decision_metrics_json to eligible case scopes (or all if none eligible)
        eligible_kpis = [k for k in kpis if k.is_eligible_scope] or kpis
        decision_metrics_out = [k.to_decision_metric_dict(include_counts=True) for k in eligible_kpis]

        # 10. Rationale (deterministic offline + optional Gemini polish)
        rationale = _build_offline_rationale(bundle, scope_rep, plan, kpis, ab_results, proposed_comparisons)
        mode = "offline_deterministic"

        llm_calls_before = len(self.gemini.usage_records)
        if self.use_llm:
            mode = "gemini_assisted"
            rationale = self._synthesize_rationale_with_gemini(bundle, plan, eligible_kpis, ab_results, rationale)
        llm_calls = [u.model_dump() for u in self.gemini.usage_records[llm_calls_before:]]

        ev_refs = ev.list_refs()
        trace = build_trace(
            bundle=bundle,
            mode=mode,
            steps=steps,
            evidence_refs=ev_refs,
            llm_calls=llm_calls,
            validation_errors=plan.validation.errors,
        )

        return CampaignPlanOutput(
            case_id=req.case_id,
            allocations_json=[a.to_output_dict() for a in plan.allocations],
            unallocated_budget_usd=plan.unallocated_budget_usd,
            decision_metrics_json=decision_metrics_out,
            creative_recommendations_json=[c.to_output_dict() for c in creative_recs],
            comparisons_json=comparisons_out,
            evidence_refs_json=[r.model_dump() for r in ev_refs],
            rationale=rationale,
            trace=trace,
        )

    def _synthesize_rationale_with_gemini(
        self,
        bundle: CaseBundle,
        plan: AllocationPlan,
        kpis: list[PlacementKPI],
        ab_results: list[AbComparisonResult],
        fallback: str,
    ) -> str:
        """Optional Gemini qualitative rationale synthesis grounded in deterministic tool outputs."""
        prompt = (
            f"Question: {bundle.request.question}\n"
            f"Allocations: {json.dumps([a.to_output_dict() for a in plan.allocations])}\n"
            f"Unallocated USD: {plan.unallocated_budget_usd}\n"
            f"KPIs: {json.dumps([k.to_decision_metric_dict() for k in kpis])}\n"
            f"AB Comparisons: {json.dumps([a.to_comparison_dict() for a in ab_results])}\n"
            'Return JSON: {"rationale": "<concise 1-3 sentence grounded summary>"}'
        )
        try:
            res = self.gemini.generate_json(prompt=prompt, purpose="rationale_synthesis")
            text = str(res.get("rationale", "")).strip()
            return text or fallback
        except Exception:
            return fallback


def _select_control_ad_and_scope(
    plan: AllocationPlan,
    kpis: list[PlacementKPI],
    scope_rep: ScopeEligibilityReport,
) -> tuple[str | None, str | None]:
    if plan.allocations:
        return plan.allocations[0].ad_variant_id, plan.allocations[0].scope_id
    eligible = [k for k in kpis if k.is_eligible_scope and k.secondary.meets_limit is True]
    if eligible:
        return eligible[0].ad_variant_id, eligible[0].scope_id
    if kpis:
        return kpis[0].ad_variant_id, kpis[0].scope_id
    if scope_rep.all_case_scopes:
        return None, scope_rep.all_case_scopes[0].scope_id
    return None, None


def _attach_test_feasibility(
    proposal: dict[str, Any],
    q_cons: ParsedQuestionConstraints,
    parsed_limits: list[Any],
    available_usd: float,
    target_deadline: str | None,
    question: str,
) -> None:
    arm_cost = q_cons.test_arm_price_usd
    setup_fee = q_cons.test_setup_fee_usd
    req_rec: int | None = None
    daily_cap: int | None = None
    rev_days: int | None = None
    start_date: str | None = None

    for pl in parsed_limits:
        if arm_cost is None and pl.test_arm_media_usd is not None:
            arm_cost = pl.test_arm_media_usd
        if pl.test_setup_fee_usd is not None:
            setup_fee = pl.test_setup_fee_usd
        if pl.test_required_recipients is not None:
            req_rec = pl.test_required_recipients
        if pl.test_daily_capacity is not None:
            daily_cap = pl.test_daily_capacity
        if pl.test_review_days is not None:
            rev_days = pl.test_review_days

    if arm_cost is None:
        return

    # Optional slot start date pattern e.g. 2026-01-28 or January 28
    date_iso = re.search(r"test slot is (\d{4}-\d{2}-\d{2})", question.lower())
    if date_iso:
        start_date = date_iso.group(1)

    feas = evaluate_test_feasibility(
        arm_media_cost_usd=arm_cost,
        available_for_test_usd=available_usd,
        setup_fee_usd=setup_fee,
        start_date_str=start_date,
        required_recipients_per_arm=req_rec,
        daily_capacity_per_arm=daily_cap,
        review_days=rev_days,
        target_deadline_str=target_deadline,
    )
    est: int | float = int(feas.estimated_cost_usd) if float(feas.estimated_cost_usd).is_integer() else feas.estimated_cost_usd
    avail: int | float = int(feas.available_for_test_usd) if float(feas.available_for_test_usd).is_integer() else feas.available_for_test_usd
    proposal["estimated_cost_usd"] = est
    proposal["available_for_test_usd"] = avail
    proposal["fits_budget"] = feas.fits_budget
    if feas.fits_deadline is not None:
        proposal["fits_deadline"] = feas.fits_deadline


def _build_creative_and_test_proposals(
    bundle: CaseBundle,
    scope_rep: ScopeEligibilityReport,
    perf: HistoricalPerformanceReport,
    kpis: list[PlacementKPI],
    ab_results: list[AbComparisonResult],
    plan: AllocationPlan,
    q_cons: ParsedQuestionConstraints,
    parsed_limits: list[Any],
    media_reports: dict[str, MediaInspectionReport],
    ev: EvidenceRegistry,
) -> tuple[list[CreativeRecommendationItem], list[dict[str, Any]]]:
    if not q_cons.wants_creative_test:
        return [], []

    req = bundle.request
    control_ad_id, control_scope_id = _select_control_ad_and_scope(plan, kpis, scope_rep)
    scope_obj = next((s for s in scope_rep.all_case_scopes if s.scope_id == control_scope_id), None)
    market_label = (scope_obj.region or scope_obj.country) if scope_obj else "target"
    rule = (
        f"Switch if the edit improves {req.objective} on {req.success_event} and "
        f"{req.secondary_metric} stays {req.secondary_operator} {req.secondary_limit_pct}% after both arms settle."
    )

    recs: list[CreativeRecommendationItem] = []
    proposals: list[dict[str, Any]] = []

    # 1. Video opening segment test
    if q_cons.wants_opening_video_test:
        candidate_ads = [a.ad_variant_id for a in plan.allocations] or ([control_ad_id] if control_ad_id else [])
        for dp in perf.case_deliveries:
            if candidate_ads and dp.ad_id not in candidate_ads:
                continue
            if len(dp.video_segments) >= 2:
                opener = dp.video_segments[0]
                best_later = max(dp.video_segments[1:], key=lambda s: s.cta_clicks_per_100_starts or -1.0)
                if (best_later.cta_clicks_per_100_starts or 0.0) > (opener.cta_clicks_per_100_starts or 0.0):
                    ts_range = format_ms_range(best_later.segment_start_ms, best_later.segment_end_ms)
                    ev.add_if_valid(
                        best_later.segment_report_id,
                        f"Segment {ts_range} drew {best_later.cta_clicks} CTA clicks from {best_later.playbacks_at_start} starts ({best_later.cta_clicks_per_100_starts}/100).",
                    )
                    ev.add_if_valid(
                        opener.segment_report_id,
                        f"Opening segment {format_ms_range(opener.segment_start_ms, opener.segment_end_ms)} drew {opener.cta_clicks} CTA clicks from {opener.playbacks_at_start} starts ({opener.cta_clicks_per_100_starts}/100).",
                    )
                    recs.append(
                        CreativeRecommendationItem(
                            ad_variant_id=dp.ad_id,
                            element="video opening",
                            reference=ts_range,
                            proposed_change=f"Open with the higher-engagement segment at {ts_range}.",
                            reason=(
                                f"Segment {ts_range} drew {best_later.cta_clicks_per_100_starts} CTA clicks per 100 starts "
                                f"versus {opener.cta_clicks_per_100_starts} in the current opening."
                            ),
                            source_id=best_later.segment_report_id,
                        )
                    )
                    prop: dict[str, Any] = {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": [f"Current {dp.ad_id} opening", f"{dp.ad_id} opening on {ts_range}"],
                        "varied": ["opening shot"],
                        "held_fixed": [f"{market_label} audience", "copy", "CTA", "offer", "placement"],
                        "decision_rule": rule,
                    }
                    _attach_test_feasibility(prop, q_cons, parsed_limits, plan.unallocated_budget_usd, req.decision_deadline, req.question)
                    proposals.append(prop)
                    return recs, proposals

    # 2. Confounded A/B follow-up test
    confounded_ab = next((ab for ab in ab_results if not ab.is_clean_isolation), None)
    if q_cons.wants_followup_isolation_test and confounded_ab is not None and control_ad_id:
        ad_obj = bundle.ads.get(control_ad_id)
        ev.add_if_valid(control_ad_id, f"Control creative copy: {ad_obj.ad_copy if ad_obj else control_ad_id}")
        recs.append(
            CreativeRecommendationItem(
                ad_variant_id=control_ad_id,
                element="isolated creative variant",
                proposed_change=f"Test a single isolated change on {control_ad_id} while holding flavor, copy, audience, and spend fixed.",
                reference=ad_obj.ad_copy if ad_obj else None,
            )
        )
        prop = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"Current {control_ad_id}", f"Isolated single-variable variant of {control_ad_id}"],
            "varied": ["single isolated visual element"],
            "held_fixed": [f"{market_label} audience", "copy", "offer", "placement", "arm spend"],
            "decision_rule": rule,
        }
        _attach_test_feasibility(prop, q_cons, parsed_limits, plan.unallocated_budget_usd, req.decision_deadline, req.question)
        proposals.append(prop)
        return recs, proposals

    # 3. Peer creative message test
    if q_cons.wants_peer_test and control_ad_id:
        peer_ad = next(
            (bundle.ads[pd.ad_id] for pd in perf.peer_deliveries if pd.ad_id in bundle.ads),
            next((a for a in bundle.ads.values() if a.ad_source == "peer"), None),
        )
        if peer_ad is not None:
            ev.add_if_valid(peer_ad.ad_id, f"Peer creative ({peer_ad.brand}): {peer_ad.ad_copy}")
        ev.add_if_valid(control_ad_id, f"Client control creative ({control_ad_id})")
        recs.append(
            CreativeRecommendationItem(
                ad_variant_id=control_ad_id,
                element="delivery copy",
                proposed_change="Test an approved client delivery message while holding the client offer, price, audience, and placement fixed.",
                reference=peer_ad.ad_copy if peer_ad else None,
            )
        )
        prop = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"Current {control_ad_id} copy", f"{control_ad_id} with approved delivery message"],
            "varied": ["approved delivery copy"],
            "held_fixed": [f"{market_label} audience", "price", "offer", "placement"],
            "decision_rule": rule,
        }
        _attach_test_feasibility(prop, q_cons, parsed_limits, plan.unallocated_budget_usd, req.decision_deadline, req.question)
        proposals.append(prop)
        return recs, proposals

    # 4. Copy / sentence A/B test
    if (q_cons.wants_copy_test or q_cons.wants_creative_test) and control_ad_id:
        ad_obj = bundle.ads.get(control_ad_id)
        mrep = media_reports.get(control_ad_id)
        sentences = mrep.sentences if mrep else (
            [s.strip() for s in re.split(r"(?<=[.!?])\s+", (ad_obj.ad_copy or "").strip()) if s.strip()]
            if ad_obj
            else []
        )
        ref_sentence = sentences[1] if len(sentences) >= 2 else (ad_obj.ad_copy if ad_obj else None)
        element_name = "second sentence of the copy" if len(sentences) >= 2 else "primary copy"
        ev.add_if_valid(control_ad_id, f"Control creative copy: {ad_obj.ad_copy if ad_obj else control_ad_id}")
        recs.append(
            CreativeRecommendationItem(
                ad_variant_id=control_ad_id,
                element=element_name,
                reference=ref_sentence,
                proposed_change="Test an explicit instruction telling users the exact verification/test check to complete before submitting.",
                reason="Clarify the required verification step while keeping creative asset, CTA, and audience fixed.",
                source_id=control_ad_id,
            )
        )
        prop = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [
                f"A: {control_ad_id} current copy",
                f"B: {control_ad_id} with explicit verification/test instruction",
            ],
            "varied": ["instruction wording"],
            "held_fixed": [f"{market_label} audience", "media asset", "CTA", "placement", "media budget per arm"],
            "decision_rule": rule,
        }
        _attach_test_feasibility(prop, q_cons, parsed_limits, plan.unallocated_budget_usd, req.decision_deadline, req.question)
        proposals.append(prop)

    return recs, proposals


def _build_offline_rationale(
    bundle: CaseBundle,
    scope_rep: ScopeEligibilityReport,
    plan: AllocationPlan,
    kpis: list[PlacementKPI],
    ab_results: list[AbComparisonResult],
    proposed_comparisons: list[dict[str, Any]],
) -> str:
    req = bundle.request
    parts: list[str] = []
    if not plan.allocations:
        reasons = "; ".join(dict.fromkeys(r.reason for r in plan.rejected_candidates[:3]))
        parts.append(
            f"Leave the ${req.budget_usd:g} budget unallocated as of {req.as_of}. "
            f"No eligible placement satisfies {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% ({reasons})."
        )
    else:
        alloc_parts = [f"{a.ad_variant_id} in {a.scope_id} (${a.allocation_usd:g})" for a in plan.allocations]
        parts.append(
            f"Fund {', '.join(alloc_parts)} for {req.objective} on {req.success_event} while keeping "
            f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
        )
        if plan.unallocated_budget_usd > 0:
            parts.append(f"${plan.unallocated_budget_usd:g} remains unallocated after eligible scope and ad limits.")

    if scope_rep.ineligible_scope_ids or scope_rep.zero_cap_scope_ids:
        parts.append(
            f"Excluded ineligible scopes ({len(scope_rep.ineligible_scope_ids)}) and $0-cap scopes ({len(scope_rep.zero_cap_scope_ids)})."
        )
    if ab_results:
        parts.append(f"Incorporated {len(ab_results)} completed A/B comparison(s) visible by {req.as_of}.")
    for prop in proposed_comparisons:
        if "fits_budget" in prop:
            fit_msg = "fits remaining budget" if prop["fits_budget"] else "exceeds remaining budget"
            parts.append(
                f"Proposed 2-arm test costs ${prop['estimated_cost_usd']:g} vs ${prop['available_for_test_usd']:g} available ({fit_msg})."
            )
    return " ".join(parts)
