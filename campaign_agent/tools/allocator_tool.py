"""#8 Budget allocation, constraint parsing, and ad-limit validation tool."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from campaign_agent.tools.data_loader import AdLimit, CaseBundle, ResolvedAdLimit
from campaign_agent.tools.kpi_tool import PlacementKPI, project_block_outcomes


class ParsedAdLimitRules(BaseModel):
    """Structured business constraints extracted deterministically from ad_limits.reason."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    is_hard_stop: bool = False
    is_indivisible_block: bool = False
    is_full_budget_reservation: bool = False
    contribution_per_outcome_usd: float | None = None
    crop_top_pct: float | None = None
    test_arm_media_usd: float | None = None
    test_setup_fee_usd: float | None = None
    test_required_recipients: int | None = None
    test_daily_capacity: int | None = None
    test_review_days: int | None = None


class ParsedQuestionConstraints(BaseModel):
    """Structured constraints parsed deterministically from request.question."""

    min_confirmed_outcomes: int | None = None
    per_ad_contributions: dict[str, float] = Field(default_factory=dict)
    is_indivisible_block_mode: bool = False
    test_arm_price_usd: float | None = None
    test_setup_fee_usd: float = 0.0
    wants_creative_test: bool = False
    wants_opening_video_test: bool = False
    wants_copy_test: bool = False
    wants_peer_test: bool = False
    wants_followup_isolation_test: bool = False


class AllocationEntry(BaseModel):
    """Single funded placement allocation."""

    ad_variant_id: str
    scope_id: str
    allocation_usd: float
    rationale_note: str = ""

    def to_output_dict(self) -> dict[str, Any]:
        """Serialize to output.csv allocations_json object format."""
        amt: int | float = int(self.allocation_usd) if float(self.allocation_usd).is_integer() else round(self.allocation_usd, 2)
        return {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope_id},
            "allocation_usd": amt,
        }


class RejectedCandidate(BaseModel):
    """Audit record explaining why a candidate placement was not funded."""

    ad_variant_id: str
    scope_id: str
    reason: str


class AllocationValidation(BaseModel):
    """Deterministic verification summary for an AllocationPlan."""

    is_valid: bool
    errors: list[str] = Field(default_factory=list)


class AllocationPlan(BaseModel):
    """Complete allocation recommendation and validation state."""

    case_id: str
    budget_usd: float
    allocations: list[AllocationEntry]
    unallocated_budget_usd: float
    rejected_candidates: list[RejectedCandidate] = Field(default_factory=list)
    validation: AllocationValidation


def parse_ad_limit_rules(limit: AdLimit) -> ParsedAdLimitRules:
    """Extract structured constraints from an active AdLimit and its reason text."""
    txt = limit.reason or ""
    low = txt.lower()

    is_hard_stop = (
        (limit.max_spend_usd is not None and limit.max_spend_usd <= 0.0)
        or (limit.remaining_capacity is not None and limit.remaining_capacity <= 0)
    )
    is_indivisible = any(
        tok in low for tok in ("indivisible booking", "no partial placement", "full block price")
    )
    is_full_res = "for this reservation only" in low or "full $" in low

    contrib_match = re.search(r"contribution is \$(\d+(?:\.\d+)?)", low)
    contrib = float(contrib_match.group(1)) if contrib_match else None

    crop_match = re.search(r"top (\d+(?:\.\d+)?)% of its height", low)
    crop_top = float(crop_match.group(1)) / 100.0 if crop_match else None

    arm_match = re.search(r"(?:media floor is|media is) \$(\d+(?:\.\d+)?)\s*(?:for each arm|per arm)", low)
    arm_media = float(arm_match.group(1)) if arm_match else None

    setup_fee: float | None = None
    if "no setup charge" in low:
        setup_fee = 0.0
    else:
        setup_match = re.search(r"setup is \$(\d+(?:\.\d+)?)", low)
        if setup_match:
            setup_fee = float(setup_match.group(1))

    req_rec_match = re.search(r"(?:must book|takes)\s+(\d+)\s+(?:distinct|unique)\s+eligible", low)
    req_rec = int(req_rec_match.group(1)) if req_rec_match else None

    cap_match = re.search(r"(\d+)\s+(?:assigned per arm per day|per arm each day)", low)
    daily_cap = int(cap_match.group(1)) if cap_match else None

    rev_match = re.search(r"allow\s+(?:(\d+)|one|two|three|four|five)\s+days?\s+after delivery", low)
    word_nums = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
    rev_days: int | None = None
    if rev_match:
        if rev_match.group(1):
            rev_days = int(rev_match.group(1))
        else:
            for w, n in word_nums.items():
                if f"allow {w} day" in low:
                    rev_days = n
                    break

    return ParsedAdLimitRules(
        limit_id=limit.limit_id,
        scope_id=limit.scope_id,
        ad_id=limit.ad_id,
        max_spend_usd=limit.max_spend_usd,
        remaining_capacity=limit.remaining_capacity,
        is_hard_stop=is_hard_stop,
        is_indivisible_block=is_indivisible,
        is_full_budget_reservation=is_full_res,
        contribution_per_outcome_usd=contrib,
        crop_top_pct=crop_top,
        test_arm_media_usd=arm_media,
        test_setup_fee_usd=setup_fee,
        test_required_recipients=req_rec,
        test_daily_capacity=daily_cap,
        test_review_days=rev_days,
    )


def parse_question_constraints(question: str) -> ParsedQuestionConstraints:
    """Extract deterministic quantitative and test-design constraints from request.question."""
    low = question.lower()
    min_out_match = re.search(r"require at least (\d+) confirmed outcomes", low)
    min_out = int(min_out_match.group(1)) if min_out_match else None

    per_ad_contrib: dict[str, float] = {}
    for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per qualifying unit\s*)?for\s+(ad_\d+)", low):
        per_ad_contrib[m.group(2)] = float(m.group(1))

    is_block = any(
        tok in low
        for tok in ("no partial blocks", "at most one complete block", "full-budget alternatives")
    )
    arm_match = re.search(r"\$(\d+(?:\.\d+)?)\s*(?:of media for each arm|-per-arm|per proposed test arm|per arm)", low)
    arm_price = float(arm_match.group(1)) if arm_match else None

    setup_match = re.search(r"setup(?:\s+fee|\s+charge)?\s+(?:of|is)\s+\$(\d+(?:\.\d+)?)", low)
    setup_fee = float(setup_match.group(1)) if setup_match else 0.0

    wants_opening = any(
        tok in low
        for tok in ("opening-shot test", "opening edit", "with a timestamp", "pickup-time selector")
    )
    wants_copy = any(
        tok in low
        for tok in (
            "testable sentence",
            "controlled test of the sentence",
            "verification-message test",
            "copy experiment",
            "switch the copy",
        )
    )
    wants_peer = (
        ("peer creative" in low or "peer performance" in low or "borrow that angle" in low)
        and ("test" in low)
    )
    wants_followup = (
        ("follow-up" in low or "isolate" in low)
        and ("framing" in low or "test" in low or "comparison" in low)
    )
    wants_creative_test = wants_opening or wants_copy or wants_peer or wants_followup or (
        "propose" in low and "test" in low
    )

    return ParsedQuestionConstraints(
        min_confirmed_outcomes=min_out,
        per_ad_contributions=per_ad_contrib,
        is_indivisible_block_mode=is_block,
        test_arm_price_usd=arm_price,
        test_setup_fee_usd=setup_fee,
        wants_creative_test=wants_creative_test,
        wants_opening_video_test=wants_opening,
        wants_copy_test=wants_copy,
        wants_peer_test=wants_peer,
        wants_followup_isolation_test=wants_followup,
    )


def _rank_key(kpi: PlacementKPI, objective: str) -> tuple[float, int, str, str]:
    if objective == "cost_per_outcome":
        val = float(kpi.primary.value) if kpi.primary.value is not None else float("inf")
        return (val, -(kpi.qualifying_outcomes or 0), kpi.scope_id, kpi.ad_variant_id)
    if objective == "max_confirmed_outcomes":
        opd = kpi.outcomes_per_dollar if kpi.outcomes_per_dollar is not None else -1.0
        return (-opd, -(kpi.qualifying_outcomes or 0), kpi.scope_id, kpi.ad_variant_id)
    # net_value
    nvpd = kpi.net_value_per_dollar if kpi.net_value_per_dollar is not None else -1e9
    return (-nvpd, -(kpi.qualifying_outcomes or 0), kpi.scope_id, kpi.ad_variant_id)


def validate_allocation_plan(
    bundle: CaseBundle,
    kpis: list[PlacementKPI],
    allocations: list[AllocationEntry],
) -> AllocationValidation:
    """Validate an allocation plan against budget, scope eligibility/caps, ad_limits, and guardrails."""
    errors: list[str] = []
    budget = bundle.request.budget_usd
    scope_map = {s.scope_id: s for s in bundle.scopes}
    kpi_map = {(k.scope_id, k.ad_variant_id): k for k in kpis}

    total = round(sum(a.allocation_usd for a in allocations), 6)
    if total > budget + 1e-6:
        errors.append(f"Total allocation ${total} exceeds budget ${budget}.")

    seen_pairs: set[tuple[str, str]] = set()
    scope_totals: dict[str, float] = {}

    for a in allocations:
        if a.allocation_usd <= 0:
            errors.append(f"Non-positive allocation {a.allocation_usd} for {a.ad_variant_id}@{a.scope_id}.")
        pair = (a.scope_id, a.ad_variant_id)
        if pair in seen_pairs:
            errors.append(f"Duplicate allocation for {a.ad_variant_id}@{a.scope_id}.")
        seen_pairs.add(pair)

        sc = scope_map.get(a.scope_id)
        if sc is None or sc.eligible != 1:
            errors.append(f"Ineligible or unknown scope {a.scope_id}.")
        scope_totals[a.scope_id] = scope_totals.get(a.scope_id, 0.0) + a.allocation_usd

        lim: ResolvedAdLimit | None = bundle.ad_limits.get(f"{a.scope_id}:{a.ad_variant_id}")
        if lim and lim.active:
            if lim.active.remaining_capacity is not None and lim.active.remaining_capacity <= 0:
                errors.append(f"{a.ad_variant_id}@{a.scope_id} has remaining_capacity=0.")
            if lim.active.max_spend_usd is not None and a.allocation_usd > lim.active.max_spend_usd + 1e-6:
                errors.append(
                    f"{a.ad_variant_id}@{a.scope_id} allocation ${a.allocation_usd} exceeds ad_limit ${lim.active.max_spend_usd}."
                )

        kpi = kpi_map.get(pair)
        if kpi is None:
            errors.append(f"No KPI evidence for {a.ad_variant_id}@{a.scope_id}.")
        elif kpi.secondary.status != "confirmed" or kpi.secondary.meets_limit is not True:
            errors.append(
                f"{a.ad_variant_id}@{a.scope_id} does not pass confirmed secondary guardrail ({kpi.secondary.status}, meets={kpi.secondary.meets_limit})."
            )

    for sid, stot in scope_totals.items():
        sc = scope_map.get(sid)
        if sc and sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
            errors.append(f"Scope {sid} total ${stot} exceeds scope cap ${sc.max_spend_usd}.")

    return AllocationValidation(is_valid=len(errors) == 0, errors=errors)


def validate_and_allocate(
    bundle: CaseBundle,
    kpis: list[PlacementKPI],
    excluded_ad_scopes: dict[tuple[str, str], str] | None = None,
    min_confirmed_outcomes: int | None = None,
    per_ad_contributions: dict[str, float] | None = None,
) -> AllocationPlan:
    """Deterministically select, size, and validate funded placements under all constraints."""
    req = bundle.request
    q_cons = parse_question_constraints(req.question)
    min_outcomes = min_confirmed_outcomes if min_confirmed_outcomes is not None else q_cons.min_confirmed_outcomes
    contrib_map = dict(q_cons.per_ad_contributions)
    if per_ad_contributions:
        contrib_map.update(per_ad_contributions)

    parsed_limits: dict[tuple[str, str], ParsedAdLimitRules] = {}
    for res_lim in bundle.ad_limits.values():
        if res_lim.active is not None:
            parsed_limits[(res_lim.scope_id, res_lim.ad_id)] = parse_ad_limit_rules(res_lim.active)
            if parsed_limits[(res_lim.scope_id, res_lim.ad_id)].contribution_per_outcome_usd is not None:
                contrib_map.setdefault(
                    res_lim.ad_id,
                    parsed_limits[(res_lim.scope_id, res_lim.ad_id)].contribution_per_outcome_usd or 0.0,
                )

    scope_map = {s.scope_id: s for s in bundle.scopes}
    excluded = excluded_ad_scopes or {}
    rejected: list[RejectedCandidate] = []
    eligible_candidates: list[PlacementKPI] = []

    for k in kpis:
        sc = scope_map.get(k.scope_id)
        if sc is None or sc.eligible != 1:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason="Ineligible scope."))
            continue
        if sc.max_spend_usd is not None and sc.max_spend_usd <= 0.0:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason="Scope spend cap is $0."))
            continue
        if (k.scope_id, k.ad_variant_id) in excluded:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason=excluded[(k.scope_id, k.ad_variant_id)]))
            continue
        plim = parsed_limits.get((k.scope_id, k.ad_variant_id))
        if plim and plim.is_hard_stop:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason=f"Active ad_limit ({plim.limit_id}) sets cap/capacity to 0."))
            continue
        if k.primary.status != "confirmed" or k.primary.value is None:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason=f"Primary metric is {k.primary.status}."))
            continue
        if k.secondary.status != "confirmed" or k.secondary.meets_limit is not True:
            rejected.append(
                RejectedCandidate(
                    ad_variant_id=k.ad_variant_id,
                    scope_id=k.scope_id,
                    reason=f"Secondary metric {k.secondary.name} is {k.secondary.status} (meets_limit={k.secondary.meets_limit}).",
                )
            )
            continue
        if min_outcomes is not None and (k.qualifying_outcomes or 0) < min_outcomes:
            rejected.append(
                RejectedCandidate(
                    ad_variant_id=k.ad_variant_id,
                    scope_id=k.scope_id,
                    reason=f"Confirmed outcomes ({k.qualifying_outcomes}) below minimum threshold ({min_outcomes}).",
                )
            )
            continue
        if req.objective == "net_value" and float(k.primary.value) <= 0.0 and not q_cons.is_indivisible_block_mode:
            rejected.append(RejectedCandidate(ad_variant_id=k.ad_variant_id, scope_id=k.scope_id, reason="Non-positive historical net value."))
            continue
        eligible_candidates.append(k)

    block_mode = q_cons.is_indivisible_block_mode or any(
        pl.is_indivisible_block or pl.is_full_budget_reservation for pl in parsed_limits.values()
    )

    allocations: list[AllocationEntry] = []
    if block_mode:
        allocations = _solve_indivisible_block(
            bundle=bundle,
            candidates=eligible_candidates,
            parsed_limits=parsed_limits,
            scope_map=scope_map,
            contrib_map=contrib_map,
            rejected=rejected,
        )
    else:
        allocations = _solve_divisible_allocation(
            bundle=bundle,
            candidates=eligible_candidates,
            parsed_limits=parsed_limits,
            scope_map=scope_map,
        )

    spent = round(sum(a.allocation_usd for a in allocations), 2)
    unalloc = round(max(0.0, req.budget_usd - spent), 2)
    if float(unalloc).is_integer():
        unalloc = float(int(unalloc))

    validation = validate_allocation_plan(bundle, kpis, allocations)
    return AllocationPlan(
        case_id=req.case_id,
        budget_usd=req.budget_usd,
        allocations=allocations,
        unallocated_budget_usd=unalloc,
        rejected_candidates=rejected,
        validation=validation,
    )


def _solve_divisible_allocation(
    bundle: CaseBundle,
    candidates: list[PlacementKPI],
    parsed_limits: dict[tuple[str, str], ParsedAdLimitRules],
    scope_map: dict[str, Any],
) -> list[AllocationEntry]:
    req = bundle.request
    remaining_budget = req.budget_usd
    remaining_scope_cap: dict[str, float] = {
        sid: (sc.max_spend_usd if sc.max_spend_usd is not None else req.budget_usd)
        for sid, sc in scope_map.items()
    }
    sorted_cands = sorted(candidates, key=lambda k: _rank_key(k, req.objective))
    allocations: list[AllocationEntry] = []

    for cand in sorted_cands:
        if remaining_budget <= 1e-6:
            break
        sc_room = remaining_scope_cap.get(cand.scope_id, 0.0)
        if sc_room <= 1e-6:
            continue
        plim = parsed_limits.get((cand.scope_id, cand.ad_variant_id))
        ad_cap = plim.max_spend_usd if (plim and plim.max_spend_usd is not None) else remaining_budget
        alloc = round(min(remaining_budget, sc_room, ad_cap), 2)
        if alloc <= 1e-6:
            continue
        allocations.append(
            AllocationEntry(
                ad_variant_id=cand.ad_variant_id,
                scope_id=cand.scope_id,
                allocation_usd=alloc,
                rationale_note=f"Ranked candidate for {req.objective} ({cand.primary.value}); secondary {cand.secondary.value}% passes {cand.secondary.operator} {cand.secondary.limit}%.",
            )
        )
        remaining_budget = round(remaining_budget - alloc, 6)
        remaining_scope_cap[cand.scope_id] = round(sc_room - alloc, 6)

    return allocations


def _solve_indivisible_block(
    bundle: CaseBundle,
    candidates: list[PlacementKPI],
    parsed_limits: dict[tuple[str, str], ParsedAdLimitRules],
    scope_map: dict[str, Any],
    contrib_map: dict[str, float],
    rejected: list[RejectedCandidate],
) -> list[AllocationEntry]:
    req = bundle.request
    best_score: float = -1e18
    best_entry: AllocationEntry | None = None

    for cand in candidates:
        plim = parsed_limits.get((cand.scope_id, cand.ad_variant_id))
        sc = scope_map[cand.scope_id]
        block_price = (
            plim.max_spend_usd
            if (plim and plim.max_spend_usd is not None)
            else (sc.max_spend_usd if sc.max_spend_usd is not None else req.budget_usd)
        )
        if block_price <= 0 or block_price > req.budget_usd + 1e-6:
            rejected.append(
                RejectedCandidate(
                    ad_variant_id=cand.ad_variant_id,
                    scope_id=cand.scope_id,
                    reason=f"Indivisible block price ${block_price} does not fit budget ${req.budget_usd}.",
                )
            )
            continue

        proj_outcomes = project_block_outcomes(
            block_budget_usd=block_price,
            historical_spend_usd=cand.spend_usd,
            historical_outcomes=cand.qualifying_outcomes or 0,
        )
        if req.objective == "net_value":
            unit_contrib = contrib_map.get(cand.ad_variant_id, req.outcome_value_usd)
            if unit_contrib is None:
                continue
            incentive = req.incentive_cost_usd or 0.0
            proj_net = round(proj_outcomes * (unit_contrib - incentive) - block_price, 2)
            if proj_net <= 0.0:
                rejected.append(
                    RejectedCandidate(
                        ad_variant_id=cand.ad_variant_id,
                        scope_id=cand.scope_id,
                        reason=f"Projected block net value (${proj_net}) is non-positive.",
                    )
                )
                continue
            score = proj_net
        elif req.objective == "max_confirmed_outcomes":
            score = float(proj_outcomes)
        else:
            score = -float(cand.primary.value or 1e9)

        if score > best_score:
            best_score = score
            best_entry = AllocationEntry(
                ad_variant_id=cand.ad_variant_id,
                scope_id=cand.scope_id,
                allocation_usd=block_price,
                rationale_note=f"Selected indivisible block (${block_price}, projected {proj_outcomes} outcomes, score={score:g}).",
            )

    return [best_entry] if best_entry is not None else []
