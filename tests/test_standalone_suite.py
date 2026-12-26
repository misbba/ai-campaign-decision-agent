"""Standalone unit and integration tests for data_loader, tools, agent, and evaluator."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import pytest

from campaign_agent.agent import CampaignPlannerAgent
from campaign_agent.config import OUTPUT_CSV_HEADER, get_gemini_api_key
from campaign_agent.evaluator import (
    evaluate_run,
    render_evaluation_markdown,
    render_usage_markdown,
)
from campaign_agent.gemini_client import GeminiClient, GeminiUnavailableError, ModelUsageRecord
from campaign_agent.tools.ab_test_tool import analyze_ab_tests, evaluate_test_feasibility
from campaign_agent.tools.allocator_tool import (
    AllocationEntry,
    parse_ad_limit_rules,
    validate_allocation_plan,
    validate_and_allocate,
)
from campaign_agent.tools.brief_tool import retrieve_brief
from campaign_agent.tools.data_loader import DatasetRepository
from campaign_agent.tools.kpi_tool import (
    PrimaryKPI,
    PlacementKPI,
    SecondaryKPI,
    check_secondary_limit,
    compute_placement_kpis,
    max_tolerable_numerator,
    project_block_outcomes,
    simulate_secondary_delta,
)
from campaign_agent.tools.media_tool import (
    extract_image_crop,
    extract_video_frames,
    format_ms_range,
    inspect_ad_media,
)
from campaign_agent.tools.performance_tool import analyze_historical_performance
from campaign_agent.tools.scope_tool import evaluate_scopes
from campaign_agent.tools.trace_tool import EvidenceRegistry, save_trace
from evaluation.main import run_evaluation
from main import run_pipeline
from tests.synthetic_fixtures import build_synthetic_dataset


@pytest.fixture(scope="module")
def syn_ds(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_synthetic_dataset(tmp_path_factory.mktemp("ds"))


def test_data_loader_read_only_cutoffs_and_media_paths(syn_ds: Path) -> None:
    with DatasetRepository(dataset_dir=syn_ds) as repo:
        summary = repo.verify_connections()
        assert summary["output_header_matches"] is True
        assert summary["scored_requests_count"] == 3
        assert summary["campaign_briefs_count"] == 2
        assert summary["ads_count"] == 5
        assert summary["missing_media_files"] == []

        with pytest.raises(sqlite3.OperationalError):
            repo._conn("ads").execute("DELETE FROM ads WHERE ad_id='ad_a1'")

        # Carousel media splitting
        ad_b1 = repo.get_ad("ad_b1")
        assert ad_b1.media_kind == "carousel"
        assert len(ad_b1.media_files) == 2

        # Temporal cutoff & supersession
        b1 = repo.load_case_bundle("syn_01", source="scored")
        sec04 = next(r for r in b1.secondary_reports["del_04"] if r.metric == "uninstall_rate")
        assert sec04.status == "pending"
        assert sec04.excluded_future_count == 1
        assert b1.ad_limits["sc_01:ad_a1"].active.limit_id == "lim_01"  # type: ignore[union-attr]
        assert b1.ad_limits["sc_01:ad_a1"].excluded_future_reported_count == 1

        b2 = repo.load_case_bundle("syn_02", source="scored")
        out06 = next(r for r in b2.outcome_reports["del_06"] if r.event == "retained_order")
        assert out06.count == 12
        assert out06.latest.report_id == "out_06_new"
        assert [s.report_id for s in out06.superseded] == ["out_06_old"]


def test_brief_scope_performance_and_kpi_tools(syn_ds: Path) -> None:
    with DatasetRepository(dataset_dir=syn_ds) as repo:
        b1 = repo.load_case_bundle("syn_01", source="scored")
        brief = retrieve_brief(b1)
        assert brief.campaign_id == "camp_alpha"
        assert brief.request_budget_usd == 180.0

        scopes = evaluate_scopes(b1)
        assert scopes.bookable_scope_ids == ["sc_01", "sc_02"]
        assert scopes.ineligible_scope_ids == ["sc_03"]

        perf = analyze_historical_performance(b1)
        assert len(perf.case_deliveries) == 5
        assert len(perf.peer_deliveries) == 1

        kpis = compute_placement_kpis(b1, perf)
        by_pair = {(k.scope_id, k.ad_variant_id): k for k in kpis}
        assert by_pair[("sc_01", "ad_a1")].primary.value == 9.0
        assert by_pair[("sc_01", "ad_a1")].secondary.meets_limit is True
        assert by_pair[("sc_01", "ad_a2")].secondary.meets_limit is False
        assert by_pair[("sc_02", "ad_a1")].secondary.status == "pending"
        assert by_pair[("sc_02", "ad_a1")].secondary.meets_limit is None

    pct, ok = check_secondary_limit(47, 50, ">=", 94.0)
    assert pct == 94.0 and ok is True
    sim = simulate_secondary_delta(1, 16, "<=", 9.0, delta_numerator=1)
    assert sim["value_pct"] == 12.5 and sim["meets_limit"] is False
    assert max_tolerable_numerator(23, "<=", 6.0) == 1
    assert project_block_outcomes(130.0, 100.0, 12) == 15


def test_ab_test_and_media_tools(syn_ds: Path, tmp_path: Path) -> None:
    with DatasetRepository(dataset_dir=syn_ds) as repo:
        b1 = repo.load_case_bundle("syn_01", source="scored")
        perf = analyze_historical_performance(b1)
        ab = analyze_ab_tests(b1, perf)
        assert len(ab) == 1
        assert ab[0].comparison_id == "ab_01"
        assert ab[0].is_clean_isolation is True

        # Pillow crop + OpenCV video frame extraction
        card_meta = inspect_ad_media(repo.get_ad("ad_b2"), crop_top_pct=0.76, output_dir=tmp_path, encode_jpeg=True)
        assert card_meta.crop_preview is not None
        assert card_meta.crop_preview.cropped_height == 76
        assert card_meta.crop_preview.saved_path is not None and card_meta.crop_preview.saved_path.is_file()

        vid_meta = extract_video_frames(
            repo.get_ad("ad_a2").media_files[0],
            video_segments=b1.video_segments["del_03"],
            out_dir=tmp_path,
            encode_jpeg=True,
        )
        assert vid_meta.fps > 0
        assert {f.timestamp_ms for f in vid_meta.extracted_frames} >= {0, 2000}
        assert format_ms_range(2000, 4000) == "00:02–00:04"

    feas = evaluate_test_feasibility(
        arm_media_cost_usd=22.0,
        setup_fee_usd=6.0,
        available_for_test_usd=52.0,
        start_date_str="2026-01-28",
        required_recipients_per_arm=15,
        daily_capacity_per_arm=18,
        review_days=2,
        target_deadline_str="2026-01-31",
    )
    assert feas.estimated_cost_usd == 50.0
    assert feas.fits_budget is True
    assert feas.fits_deadline is True


def test_allocator_trace_offline_gemini_and_agent_pipeline(syn_ds: Path, tmp_path: Path) -> None:
    client = GeminiClient(api_key="")
    assert client.is_available is False
    with pytest.raises(GeminiUnavailableError):
        client.generate_json("test")
    key = get_gemini_api_key()
    assert key is None or isinstance(key, str)

    with DatasetRepository(dataset_dir=syn_ds) as repo:
        agent = CampaignPlannerAgent(repo=repo, gemini_client=client, use_llm=True)
        assert agent.use_llm is False

        b1 = repo.load_case_bundle("syn_01", source="scored")
        out1 = agent.plan_case(b1, inspect_media=True)
        assert out1.trace.validation_errors == []
        got1 = {(a["scope"]["scope_id"], a["ad_variant_id"]): a["allocation_usd"] for a in out1.allocations_json}
        assert got1 == {("sc_01", "ad_a1"): 55, ("sc_02", "ad_a2"): 100}
        assert out1.unallocated_budget_usd == 25
        assert len(out1.creative_recommendations_json) == 1
        assert out1.creative_recommendations_json[0]["reference"] == "00:02–00:04"

        # Indivisible block (syn_02): $130 block beats $70 block
        b2 = repo.load_case_bundle("syn_02", source="scored")
        out2 = agent.plan_case(b2, inspect_media=False)
        assert len(out2.allocations_json) == 1
        assert out2.allocations_json[0]["ad_variant_id"] == "ad_b1"
        assert out2.allocations_json[0]["allocation_usd"] == 130
        assert out2.unallocated_budget_usd == 10

        # Unsupported pending (syn_03): $0 allocated, $100 unallocated
        b3 = repo.load_case_bundle("syn_03", source="scored")
        out3 = agent.plan_case(b3, inspect_media=False)
        assert out3.allocations_json == []
        assert out3.unallocated_budget_usd == 100

        # Grounding guard & trace save
        ev = EvidenceRegistry(b1)
        with pytest.raises(ValueError):
            ev.add("nonexistent_id", "invalid")
        tpath = save_trace(out1.trace, tmp_path / "traces")
        assert tpath.is_file()

        # Validation catches guardrail breach
        k1 = compute_placement_kpis(b1, analyze_historical_performance(b1))
        bad = validate_allocation_plan(b1, k1, [AllocationEntry(ad_variant_id="ad_a2", scope_id="sc_01", allocation_usd=50.0)])
        assert bad.is_valid is False

        # Parse ad limit rules
        parsed_lim = parse_ad_limit_rules(b2.ad_limits["sc_04:ad_b1"].active)  # type: ignore[arg-type]
        assert parsed_lim.is_indivisible_block is True


def test_cli_pipeline_and_evaluator_end_to_end_and_adversarial(syn_ds: Path, tmp_path: Path) -> None:
    out_csv = tmp_path / "output.csv"
    traces_dir = tmp_path / "traces"
    eval_md = tmp_path / "evaluation.md"
    usage_md = tmp_path / "usage_report.md"

    summary = run_pipeline(
        source="scored",
        dataset_dir=syn_ds,
        output_csv=out_csv,
        traces_dir=traces_dir,
        offline=True,
        inspect_media=True,
        dry_run=False,
    )
    assert summary["cases_processed"] == 3
    assert summary["llm_calls"] == 0
    assert b"\r\n" not in out_csv.read_bytes()

    report = run_evaluation(
        source="scored",
        dataset_dir=syn_ds,
        output_csv=out_csv,
        traces_dir=traces_dir,
        eval_md_path=eval_md,
        usage_md_path=usage_md,
        generate_in_temp=False,
        offline=True,
    )
    assert report.overall_passed is True
    assert report.pass_count == 3
    assert report.fail_count == 0
    assert eval_md.is_file() and usage_md.is_file()
    assert "Total model calls:** 0" in usage_md.read_text(encoding="utf-8")

    # Adversarial check: future citation + tampered KPI + CRLF detected by evaluator
    with out_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    refs = json.loads(rows[0]["evidence_refs_json"])
    refs.append({"source_id": "sec_04_fut", "detail": "Leaked future report"})
    rows[0]["evidence_refs_json"] = json.dumps(refs, separators=(",", ":"))
    bad_csv = tmp_path / "bad.csv"
    with bad_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUTPUT_CSV_HEADER, lineterminator="\r\n")
        w.writeheader()
        w.writerows(rows)

    with DatasetRepository(dataset_dir=syn_ds) as repo:
        bad_rep = evaluate_run(repo=repo, output_csv=bad_csv, traces_dir=traces_dir, source="scored")
    assert bad_rep.overall_passed is False
    assert any("CRLF" in e for e in bad_rep.schema_errors)
    v1 = next(v for v in bad_rep.verdicts if v.case_id == "syn_01")
    assert v1.evidence_status == "FAIL"
    assert any("Future-leak" in i for i in v1.evidence_issues)

    # Usage cost formatting math
    md = render_usage_markdown(
        [ModelUsageRecord(model_name="gemini-2.5-flash", purpose="test", input_tokens=1_000_000, output_tokens=500_000, total_tokens=1_500_000, latency_ms=100)],
        num_requests=10,
        run_label="unit",
    )
    assert "$0.450000" in md and "$0.045000" in md
