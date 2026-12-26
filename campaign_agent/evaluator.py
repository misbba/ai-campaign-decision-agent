"""Independent evaluation framework auditing CSV schema, Evidence, Reasoning, and Decisions."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from campaign_agent.config import OUTPUT_CSV_HEADER
from campaign_agent.gemini_client import ModelUsageRecord
from campaign_agent.tools.allocator_tool import (
    parse_ad_limit_rules,
    parse_question_constraints,
)
from campaign_agent.tools.data_loader import CaseBundle, DatasetRepository
from campaign_agent.tools.kpi_tool import check_secondary_limit
from campaign_agent.tools.media_tool import format_ms_range
from campaign_agent.tools.performance_tool import analyze_historical_performance


class CaseEvaluationVerdict(BaseModel):
    """Per-case evaluation verdict across Evidence, Reasoning, and Decision."""

    case_id: str
    verdict: Literal["PASS", "FAIL"]
    evidence_status: Literal["PASS", "FAIL"]
    reasoning_status: Literal["PASS", "FAIL"]
    decision_status: Literal["PASS", "FAIL"]
    evidence_issues: list[str] = Field(default_factory=list)
    reasoning_issues: list[str] = Field(default_factory=list)
    decision_issues: list[str] = Field(default_factory=list)
    steps_reviewed: list[str] = Field(default_factory=list)
    summary_reason: str


class DatasetEvaluationReport(BaseModel):
    """Aggregate evaluation report across an entire output CSV + trace directory."""

    source_name: str
    total_expected_cases: int
    total_csv_rows: int
    schema_errors: list[str] = Field(default_factory=list)
    duplicate_case_ids: list[str] = Field(default_factory=list)
    missing_case_ids: list[str] = Field(default_factory=list)
    extra_case_ids: list[str] = Field(default_factory=list)
    pass_count: int = 0
    fail_count: int = 0
    verdicts: list[CaseEvaluationVerdict] = Field(default_factory=list)

    @property
    def overall_passed(self) -> bool:
        return (
            not self.schema_errors
            and not self.duplicate_case_ids
            and not self.missing_case_ids
            and not self.extra_case_ids
            and self.fail_count == 0
        )


# Gemini Flash reference pricing per 1M tokens (USD) for transparent cost estimation when live calls occur.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
}


def validate_output_csv_schema(
    output_csv: Path,
    expected_case_ids: list[str],
) -> tuple[dict[str, dict[str, Any]], list[str], list[str], list[str], list[str], int]:
    """Validate UTF-8, LF endings, header, unique/complete case_ids, and JSON columns."""
    schema_errors: list[str] = []
    if not output_csv.is_file():
        return {}, [f"Output CSV not found: {output_csv}"], [], list(expected_case_ids), [], 0

    raw_bytes = output_csv.read_bytes()
    if b"\r\n" in raw_bytes:
        schema_errors.append("Output CSV contains CRLF line endings; LF required.")
    try:
        raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        schema_errors.append(f"Output CSV is not valid UTF-8: {exc}")
        return {}, schema_errors, [], list(expected_case_ids), [], 0

    json_cols = (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    )

    rows_by_id: dict[str, dict[str, Any]] = {}
    duplicates: list[str] = []
    total_rows = 0

    with output_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            return {}, ["Output CSV is empty."], [], list(expected_case_ids), [], 0
        if header != OUTPUT_CSV_HEADER:
            schema_errors.append(f"Header mismatch: got {header}, expected {OUTPUT_CSV_HEADER}")

        for idx, raw_row in enumerate(reader, start=2):
            total_rows += 1
            if len(raw_row) != len(OUTPUT_CSV_HEADER):
                schema_errors.append(f"Row {idx} column count {len(raw_row)} != {len(OUTPUT_CSV_HEADER)}")
                continue
            row = dict(zip(OUTPUT_CSV_HEADER, raw_row))
            cid = row["case_id"].strip()
            if not cid:
                schema_errors.append(f"Row {idx} has empty case_id.")
                continue
            if cid in rows_by_id:
                if cid not in duplicates:
                    duplicates.append(cid)
                continue

            parsed_row: dict[str, Any] = {"case_id": cid, "rationale": row["rationale"]}
            try:
                parsed_row["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
            except ValueError:
                schema_errors.append(f"{cid}: invalid unallocated_budget_usd '{row['unallocated_budget_usd']}'")
                parsed_row["unallocated_budget_usd"] = None

            for col in json_cols:
                cell = row[col]
                if "\n" in cell or "\r" in cell:
                    schema_errors.append(f"{cid}: {col} is not compact single-line JSON.")
                try:
                    val = json.loads(cell)
                    if not isinstance(val, list):
                        schema_errors.append(f"{cid}: {col} must be a JSON array, got {type(val).__name__}.")
                        val = []
                    elif not all(isinstance(item, dict) for item in val):
                        schema_errors.append(f"{cid}: {col} elements must all be JSON objects.")
                    parsed_row[col] = val
                except json.JSONDecodeError as exc:
                    schema_errors.append(f"{cid}: invalid JSON in {col}: {exc}")
                    parsed_row[col] = []

            rows_by_id[cid] = parsed_row

    expected_set = set(expected_case_ids)
    got_set = set(rows_by_id.keys())
    missing = [c for c in expected_case_ids if c not in got_set]
    extra = sorted(got_set - expected_set)
    return rows_by_id, schema_errors, duplicates, missing, extra, total_rows


def _build_future_source_ids(repo: DatasetRepository, bundle: CaseBundle) -> tuple[set[str], set[str]]:
    """Collect IDs that violate as_of or were superseded by a newer report/limit <= as_of."""
    as_of = bundle.request.as_of
    future_ids: set[str] = set()
    superseded_ids: set[str] = set()

    all_deliveries = bundle.deliveries + bundle.referenced_deliveries + bundle.peer_deliveries
    dids = [d.delivery_id for d in all_deliveries]
    sids = [s.scope_id for s in bundle.scopes]

    if dids:
        ph = ",".join("?" * len(dids))
        for r in repo._conn("outcome_reports").execute(
            f"SELECT report_id, reported_on FROM outcome_reports WHERE delivery_id IN ({ph})", dids
        ):
            if r["reported_on"] > as_of:
                future_ids.add(r["report_id"])
        for r in repo._conn("secondary_reports").execute(
            f"SELECT report_id, reported_on FROM secondary_reports WHERE delivery_id IN ({ph})", dids
        ):
            if r["reported_on"] > as_of:
                future_ids.add(r["report_id"])
        for r in repo._conn("ab_tests").execute(
            f"SELECT comparison_id, reported_on FROM ab_tests WHERE delivery_id IN ({ph})", dids
        ):
            if r["reported_on"] > as_of:
                future_ids.add(r["comparison_id"])
        for r in repo._conn("video_segment_metrics").execute(
            f"SELECT segment_report_id, reported_on FROM video_segment_metrics WHERE delivery_id IN ({ph})", dids
        ):
            if r["reported_on"] > as_of:
                future_ids.add(r["segment_report_id"])

    if sids:
        sph = ",".join("?" * len(sids))
        for r in repo._conn("ad_limits").execute(
            f"SELECT limit_id, reported_on, effective_on FROM ad_limits WHERE scope_id IN ({sph})", sids
        ):
            if r["reported_on"] > as_of:
                future_ids.add(r["limit_id"])

    for reps in bundle.outcome_reports.values():
        for rep in reps:
            for sup in rep.superseded:
                superseded_ids.add(sup.report_id)
    for reps in bundle.secondary_reports.values():
        for rep in reps:
            for sup in rep.superseded:
                superseded_ids.add(sup.report_id)
    for lim in bundle.ad_limits.values():
        for sup in lim.superseded_active:
            superseded_ids.add(sup.limit_id)

    return future_ids, superseded_ids


def _valid_bundle_source_ids(bundle: CaseBundle) -> set[str]:
    valid: set[str] = {bundle.request.case_id, bundle.brief.campaign_id}
    valid.update(s.scope_id for s in bundle.scopes)
    valid.update(bundle.referenced_scopes.keys())
    valid.update(bundle.ads.keys())
    for d in bundle.deliveries + bundle.referenced_deliveries + bundle.peer_deliveries:
        valid.add(d.delivery_id)
    for reps in bundle.outcome_reports.values():
        for r in reps:
            valid.add(r.latest.report_id)
    for reps in bundle.secondary_reports.values():
        for r in reps:
            valid.add(r.latest.report_id)
    for lim in bundle.ad_limits.values():
        if lim.active is not None:
            valid.add(lim.active.limit_id)
        for up in lim.upcoming:
            valid.add(up.limit_id)
    valid.update(bundle.ab_tests.keys())
    for segs in bundle.video_segments.values():
        for seg in segs:
            valid.add(seg.segment_report_id)
    return valid


def _check_evidence(
    repo: DatasetRepository,
    bundle: CaseBundle,
    row: dict[str, Any],
    trace_data: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    issues: list[str] = []
    steps_reviewed: list[str] = []
    req = bundle.request
    valid_ids = _valid_bundle_source_ids(bundle)
    future_ids, superseded_ids = _build_future_source_ids(repo, bundle)

    # 1. Brief retrieval & trace checks
    if trace_data is None:
        issues.append("Missing case execution trace.")
    else:
        steps = trace_data.get("steps", [])
        steps_reviewed = [str(s.get("step", "")) for s in steps if s.get("step")]
        brief_step = next((s for s in steps if s.get("step") == "brief"), None)
        if not brief_step or brief_step.get("data", {}).get("campaign_id") != req.campaign_id:
            issues.append(f"Brief retrieval step missing or mismatched campaign_id != {req.campaign_id}.")
        if trace_data.get("as_of") != req.as_of:
            issues.append(f"Trace as_of {trace_data.get('as_of')} != request as_of {req.as_of}.")

    # 2. Citation grounding, future-leak detection, and superseded-record checks
    refs: list[dict[str, Any]] = row.get("evidence_refs_json", [])
    if not refs:
        issues.append("evidence_refs_json is empty.")
    for ref in refs:
        sid = str(ref.get("source_id", "")).strip()
        det = str(ref.get("detail", "")).strip()
        if not sid or not det:
            issues.append("evidence_refs_json contains entry with empty source_id or detail.")
            continue
        if sid in future_ids:
            issues.append(f"Future-leak violation: cited source_id '{sid}' reported after as_of={req.as_of}.")
        elif sid in superseded_ids:
            issues.append(f"Superseded source_id '{sid}' cited instead of latest snapshot <= {req.as_of}.")
        elif sid not in valid_ids:
            issues.append(f"Ungrounded citation: source_id '{sid}' not in CaseBundle.")

    # 3. Creative recommendation citations & references
    valid_seg_ranges = {
        format_ms_range(seg.segment_start_ms, seg.segment_end_ms)
        for segs in bundle.video_segments.values()
        for seg in segs
    }
    for crec in row.get("creative_recommendations_json", []):
        ad_id = crec.get("ad_variant_id")
        if ad_id is not None and ad_id not in bundle.ads:
            issues.append(f"Creative recommendation references unknown ad_variant_id '{ad_id}'.")
        if not str(crec.get("element", "")).strip() or not str(crec.get("proposed_change", "")).strip():
            issues.append("Creative recommendation missing element or proposed_change.")
        src_id = crec.get("source_id")
        if src_id is not None:
            if src_id in future_ids:
                issues.append(f"Creative recommendation cites future source_id '{src_id}'.")
            elif src_id not in valid_ids:
                issues.append(f"Creative recommendation cites ungrounded source_id '{src_id}'.")
        ref_str = str(crec.get("reference") or "")
        if re.fullmatch(r"\d{2}:\d{2}(?:\.\d+)?–\d{2}:\d{2}(?:\.\d+)?", ref_str):
            if valid_seg_ranges and ref_str not in valid_seg_ranges:
                issues.append(f"Video timestamp reference '{ref_str}' not found in video_segment_metrics.")

    return issues, steps_reviewed


def _check_reasoning(
    bundle: CaseBundle,
    row: dict[str, Any],
    trace_data: dict[str, Any] | None,
) -> list[str]:
    issues: list[str] = []
    req = bundle.request
    perf = analyze_historical_performance(bundle)
    q_cons = parse_question_constraints(req.question)
    contrib_overrides: dict[str, float] = dict(q_cons.per_ad_contributions)
    for rlim in bundle.ad_limits.values():
        if rlim.active:
            parsed = parse_ad_limit_rules(rlim.active)
            if parsed.contribution_per_outcome_usd is not None:
                contrib_overrides[rlim.ad_id] = parsed.contribution_per_outcome_usd

    placement_by_pair = {(p.scope_id, p.ad_id): p for p in perf.placements}
    dm_list: list[dict[str, Any]] = row.get("decision_metrics_json", [])
    seen_dm_pairs: set[tuple[str, str]] = set()

    for dm in dm_list:
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        pair = (sid, aid)
        if pair in seen_dm_pairs:
            issues.append(f"Duplicate decision_metrics entry for {aid}@{sid}.")
            continue
        seen_dm_pairs.add(pair)
        p = placement_by_pair.get(pair)
        if p is None:
            issues.append(f"decision_metrics references unknown placement {aid}@{sid}.")
            continue

        # Validate primary KPI calculation
        prim = dm.get("primary") or {}
        if prim.get("name") != req.objective:
            issues.append(f"{aid}@{sid}: primary.name '{prim.get('name')}' != '{req.objective}'.")
        expected_p_status = p.qualifying_status
        if req.objective == "cost_per_outcome" and p.qualifying_status == "confirmed" and (p.qualifying_outcomes or 0) <= 0:
            expected_p_status = "unavailable"
        if req.objective == "net_value" and p.qualifying_status == "confirmed":
            if contrib_overrides.get(aid, req.outcome_value_usd) is None:
                expected_p_status = "unavailable"
        if prim.get("status") != expected_p_status:
            issues.append(f"{aid}@{sid}: primary.status '{prim.get('status')}' != expected '{expected_p_status}'.")
        if expected_p_status == "confirmed":
            outcomes = p.qualifying_outcomes or 0
            if req.objective == "cost_per_outcome":
                exp_val = round(p.spend_usd / outcomes, 2)
            elif req.objective == "max_confirmed_outcomes":
                exp_val = outcomes
            else:
                unit_val = contrib_overrides.get(aid, req.outcome_value_usd) or 0.0
                inc = req.incentive_cost_usd or 0.0
                exp_val = round(outcomes * (unit_val - inc) - p.spend_usd, 2)
            got_val = prim.get("value")
            if got_val is None or abs(float(got_val) - float(exp_val)) > 0.02:
                issues.append(f"{aid}@{sid}: primary.value {got_val} != expected {exp_val}.")
        elif prim.get("value") is not None:
            issues.append(f"{aid}@{sid}: primary.value must be null when status is '{expected_p_status}'.")

        # Validate secondary KPI calculation & pending/confirmed/unavailable handling
        sec = dm.get("secondary") or {}
        if sec.get("status") != p.secondary_status:
            issues.append(f"{aid}@{sid}: secondary.status '{sec.get('status')}' != '{p.secondary_status}'.")
        if sec.get("operator") != req.secondary_operator or float(sec.get("limit", -1)) != req.secondary_limit_pct:
            issues.append(f"{aid}@{sid}: secondary operator/limit mismatch.")
        if p.secondary_status == "confirmed" and p.secondary_numerator is not None and p.secondary_denominator:
            exp_pct, exp_meets = check_secondary_limit(
                p.secondary_numerator,
                p.secondary_denominator,
                req.secondary_operator,
                req.secondary_limit_pct,
            )
            if sec.get("value") is None or abs(float(sec["value"]) - exp_pct) > 0.02:
                issues.append(f"{aid}@{sid}: secondary.value {sec.get('value')} != expected {exp_pct}.")
            if sec.get("meets_limit") is not exp_meets:
                issues.append(f"{aid}@{sid}: secondary.meets_limit {sec.get('meets_limit')} != expected {exp_meets}.")
        else:
            if sec.get("value") is not None or sec.get("meets_limit") is not None:
                issues.append(f"{aid}@{sid}: pending/unavailable secondary metric must have null value and meets_limit.")

    # Validate A/B comparisons
    comps = row.get("comparisons_json", [])
    analyzed_ids = {c.get("comparison_id") for c in comps if c.get("status") == "analyzed"}
    expected_ab_ids = set(bundle.ab_tests.keys())
    if expected_ab_ids and not expected_ab_ids.issubset(analyzed_ids):
        missing_ab = sorted(expected_ab_ids - analyzed_ids)
        issues.append(f"Missing analyzed A/B comparisons in comparisons_json: {missing_ab}.")
    for c in comps:
        st = c.get("status")
        if st not in ("analyzed", "proposed"):
            issues.append(f"Invalid comparison status '{st}'.")
            continue
        for list_field in ("arms", "varied", "held_fixed"):
            if not isinstance(c.get(list_field), list) or not c.get(list_field):
                issues.append(f"Comparison ({st}) missing non-empty list '{list_field}'.")
        if st == "analyzed":
            cid = c.get("comparison_id")
            if cid not in expected_ab_ids:
                issues.append(f"Analyzed comparison cites unknown/future comparison_id '{cid}'.")
            if not str(c.get("finding", "")).strip():
                issues.append(f"Analyzed comparison '{cid}' has empty finding.")
        else:
            if c.get("comparison_id") is not None:
                issues.append("Proposed comparison must have comparison_id=null.")
            if not str(c.get("decision_rule", "")).strip():
                issues.append("Proposed comparison missing decision_rule.")
            if "estimated_cost_usd" in c and "available_for_test_usd" in c and "fits_budget" in c:
                expected_fit = float(c["available_for_test_usd"]) + 1e-9 >= float(c["estimated_cost_usd"])
                if bool(c["fits_budget"]) != expected_fit:
                    issues.append("Proposed comparison fits_budget disagrees with estimated_cost_usd vs available_for_test_usd.")

    if not str(row.get("rationale", "")).strip():
        issues.append("Rationale is empty.")

    if trace_data is not None and trace_data.get("validation_errors"):
        issues.append(f"Agent trace recorded validation_errors: {trace_data['validation_errors']}")

    return issues


def _check_decision(
    bundle: CaseBundle,
    row: dict[str, Any],
) -> list[str]:
    issues: list[str] = []
    req = bundle.request
    scope_map = {s.scope_id: s for s in bundle.scopes}
    perf = analyze_historical_performance(bundle)
    placement_by_pair = {(p.scope_id, p.ad_id): p for p in perf.placements}
    q_cons = parse_question_constraints(req.question)

    allocs: list[dict[str, Any]] = row.get("allocations_json", [])
    unalloc = row.get("unallocated_budget_usd")
    if unalloc is None or unalloc < -1e-6:
        issues.append(f"Invalid unallocated_budget_usd: {unalloc}.")
        return issues

    total_alloc = sum(float(a.get("allocation_usd", 0.0)) for a in allocs)
    if abs((total_alloc + float(unalloc)) - req.budget_usd) > 0.01:
        issues.append(
            f"Budget reconciliation failure: alloc({total_alloc}) + unalloc({unalloc}) != budget({req.budget_usd})."
        )

    scope_totals: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()
    indivisible_flag = q_cons.is_indivisible_block_mode or any(
        lim.active is not None and (parse_ad_limit_rules(lim.active).is_indivisible_block or parse_ad_limit_rules(lim.active).is_full_budget_reservation)
        for lim in bundle.ad_limits.values()
    )
    if indivisible_flag and len(allocs) > 1:
        issues.append(f"Indivisible block constraint violated: {len(allocs)} blocks funded instead of <= 1.")

    for a in allocs:
        aid = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id")
        amt = float(a.get("allocation_usd", 0.0))
        if amt <= 0:
            issues.append(f"Non-positive allocation {amt} for {aid}@{sid}.")
        pair = (sid, aid)
        if pair in seen_pairs:
            issues.append(f"Duplicate allocation for {aid}@{sid}.")
        seen_pairs.add(pair)

        sc = scope_map.get(sid)
        if sc is None or sc.eligible != 1:
            issues.append(f"Funded placement {aid}@{sid} uses ineligible or external scope.")
        elif sc.max_spend_usd is not None and sc.max_spend_usd <= 0:
            issues.append(f"Funded placement {aid}@{sid} uses $0-cap scope.")
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        rlim = bundle.ad_limits.get(f"{sid}:{aid}")
        if rlim and rlim.active:
            act = rlim.active
            if act.remaining_capacity is not None and act.remaining_capacity <= 0:
                issues.append(f"Funded placement {aid}@{sid} violates remaining_capacity=0 ({act.limit_id}).")
            if act.max_spend_usd is not None and amt > act.max_spend_usd + 1e-6:
                issues.append(f"Funded placement {aid}@{sid} (${amt}) exceeds active ad_limit ${act.max_spend_usd} ({act.limit_id}).")
            parsed_lim = parse_ad_limit_rules(act)
            if (parsed_lim.is_indivisible_block or parsed_lim.is_full_budget_reservation) and act.max_spend_usd is not None:
                if abs(amt - act.max_spend_usd) > 1e-6:
                    issues.append(f"Indivisible block {aid}@{sid} allocated ${amt} instead of exact block price ${act.max_spend_usd}.")

        p = placement_by_pair.get(pair)
        if p is None:
            issues.append(f"Funded placement {aid}@{sid} has no historical evidence.")
        else:
            if p.qualifying_status != "confirmed":
                issues.append(f"Funded placement {aid}@{sid} has {p.qualifying_status} primary outcomes.")
            if p.secondary_status != "confirmed" or p.secondary_numerator is None or not p.secondary_denominator:
                issues.append(f"Funded placement {aid}@{sid} lacks confirmed secondary metric.")
            else:
                _, meets = check_secondary_limit(
                    p.secondary_numerator,
                    p.secondary_denominator,
                    req.secondary_operator,
                    req.secondary_limit_pct,
                )
                if not meets:
                    issues.append(f"Funded placement {aid}@{sid} fails secondary limit ({req.secondary_operator} {req.secondary_limit_pct}%).")

    for sid, stot in scope_totals.items():
        sc = scope_map.get(sid)
        if sc and sc.max_spend_usd is not None and stot > sc.max_spend_usd + 1e-6:
            issues.append(f"Scope {sid} total ${stot} exceeds scope max_spend_usd ${sc.max_spend_usd}.")

    return issues


def evaluate_run(
    repo: DatasetRepository,
    output_csv: Path,
    traces_dir: Path,
    source: Literal["scored", "sample"] | Path = "scored",
) -> DatasetEvaluationReport:
    """Evaluate a complete generated CSV and trace directory against the dataset."""
    requests = repo.load_requests(source)
    expected_ids = [r.case_id for r in requests]
    rows_by_id, schema_errors, duplicates, missing, extra, total_rows = validate_output_csv_schema(
        output_csv=output_csv,
        expected_case_ids=expected_ids,
    )

    verdicts: list[CaseEvaluationVerdict] = []
    pass_cnt = 0
    fail_cnt = 0

    for req in requests:
        cid = req.case_id
        row = rows_by_id.get(cid)
        if row is None:
            fail_cnt += 1
            verdicts.append(
                CaseEvaluationVerdict(
                    case_id=cid,
                    verdict="FAIL",
                    evidence_status="FAIL",
                    reasoning_status="FAIL",
                    decision_status="FAIL",
                    evidence_issues=["Row missing from output CSV."],
                    summary_reason="Missing row in output CSV.",
                )
            )
            continue

        trace_path = traces_dir / f"{cid}.json"
        trace_data = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else None
        bundle = repo.load_case_bundle(cid, source=source)

        ev_issues, steps_reviewed = _check_evidence(repo, bundle, row, trace_data)
        rs_issues = _check_reasoning(bundle, row, trace_data)
        dc_issues = _check_decision(bundle, row)

        ev_status: Literal["PASS", "FAIL"] = "PASS" if not ev_issues else "FAIL"
        rs_status: Literal["PASS", "FAIL"] = "PASS" if not rs_issues else "FAIL"
        dc_status: Literal["PASS", "FAIL"] = "PASS" if not dc_issues else "FAIL"
        overall: Literal["PASS", "FAIL"] = (
            "PASS" if (ev_status == "PASS" and rs_status == "PASS" and dc_status == "PASS") else "FAIL"
        )
        if overall == "PASS":
            pass_cnt += 1
            reason = "All Evidence, Reasoning, and Decision checks passed."
        else:
            fail_cnt += 1
            all_err = ev_issues + rs_issues + dc_issues
            reason = "; ".join(all_err[:3])

        verdicts.append(
            CaseEvaluationVerdict(
                case_id=cid,
                verdict=overall,
                evidence_status=ev_status,
                reasoning_status=rs_status,
                decision_status=dc_status,
                evidence_issues=ev_issues,
                reasoning_issues=rs_issues,
                decision_issues=dc_issues,
                steps_reviewed=steps_reviewed,
                summary_reason=reason,
            )
        )

    return DatasetEvaluationReport(
        source_name=str(source),
        total_expected_cases=len(expected_ids),
        total_csv_rows=total_rows,
        schema_errors=schema_errors,
        duplicate_case_ids=duplicates,
        missing_case_ids=missing,
        extra_case_ids=extra,
        pass_count=pass_cnt,
        fail_count=fail_cnt,
        verdicts=verdicts,
    )


def render_evaluation_markdown(report: DatasetEvaluationReport) -> str:
    """Render evaluation.md containing run summary and one verdict per case_id."""
    lines = [
        "# Campaign Agent Evaluation Report",
        "",
        f"- **Request source:** `{report.source_name}`",
        f"- **Expected cases:** {report.total_expected_cases}",
        f"- **CSV data rows:** {report.total_csv_rows}",
        f"- **Passed:** {report.pass_count}",
        f"- **Failed:** {report.fail_count}",
        f"- **Schema errors:** {len(report.schema_errors)}",
        f"- **Duplicate case IDs:** {report.duplicate_case_ids or 'None'}",
        f"- **Missing case IDs:** {report.missing_case_ids or 'None'}",
        f"- **Extra case IDs:** {report.extra_case_ids or 'None'}",
        "",
    ]
    if report.schema_errors:
        lines.append("## Schema Errors")
        lines.extend(f"- {err}" for err in report.schema_errors)
        lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Steps | Reason |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for v in report.verdicts:
        steps = ", ".join(v.steps_reviewed) if v.steps_reviewed else "-"
        reason = v.summary_reason.replace("|", "\\|")
        lines.append(
            f"| {v.case_id} | {v.verdict} | {v.evidence_status} | {v.reasoning_status} | {v.decision_status} | {steps} | {reason} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_evaluation_markdown(report: DatasetEvaluationReport, out_path: Path) -> Path:
    """Write evaluation.md with UTF-8 and LF line endings."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_evaluation_markdown(report), encoding="utf-8", newline="\n")
    return out_path


def render_usage_markdown(
    usage_records: list[ModelUsageRecord],
    num_requests: int,
    run_label: str,
) -> str:
    """Render usage_report.md from actual recorded ModelUsageRecord entries."""
    by_model: dict[str, dict[str, int]] = {}
    for rec in usage_records:
        bucket = by_model.setdefault(
            rec.model_name,
            {"calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        )
        bucket["calls"] += 1
        bucket["input_tokens"] += rec.input_tokens
        bucket["output_tokens"] += rec.output_tokens
        bucket["total_tokens"] += rec.total_tokens

    total_calls = sum(v["calls"] for v in by_model.values())
    total_in = sum(v["input_tokens"] for v in by_model.values())
    total_out = sum(v["output_tokens"] for v in by_model.values())
    total_tok = sum(v["total_tokens"] for v in by_model.values())

    total_cost = 0.0
    for model, stats in by_model.items():
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
        total_cost += (stats["input_tokens"] / 1_000_000.0) * in_rate + (stats["output_tokens"] / 1_000_000.0) * out_rate

    denom = max(1, num_requests)
    avg_tok = total_tok / denom
    avg_cost = total_cost / denom

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Run scope:** `{run_label}`",
        f"- **Requests processed:** {num_requests}",
        f"- **Execution mode:** {'Offline deterministic (no live LLM calls)' if total_calls == 0 else 'Gemini API assisted'}",
        f"- **Total model calls:** {total_calls}",
        f"- **Total input tokens:** {total_in}",
        f"- **Total output tokens:** {total_out}",
        f"- **Total tokens:** {total_tok}",
        f"- **Average tokens per request:** {avg_tok:.2f}",
        f"- **Estimated total cost (USD):** ${total_cost:.6f}",
        f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    if not by_model:
        lines.append("| None (offline deterministic) | N/A | 0 | 0 | 0 | 0 | $0.000000 |")
    else:
        for model, stats in sorted(by_model.items()):
            in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
            cost = (stats["input_tokens"] / 1_000_000.0) * in_rate + (stats["output_tokens"] / 1_000_000.0) * out_rate
            lines.append(
                f"| Google Gemini | {model} | {stats['calls']} | {stats['input_tokens']} | {stats['output_tokens']} | {stats['total_tokens']} | ${cost:.6f} |"
            )
    lines.append("")
    return "\n".join(lines)


def write_usage_markdown(
    usage_records: list[ModelUsageRecord],
    num_requests: int,
    run_label: str,
    out_path: Path,
) -> Path:
    """Write usage_report.md with UTF-8 and LF line endings."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        render_usage_markdown(usage_records, num_requests=num_requests, run_label=run_label),
        encoding="utf-8",
        newline="\n",
    )
    return out_path
