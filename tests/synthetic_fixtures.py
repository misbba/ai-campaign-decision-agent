"""Shared synthetic dataset builder for standalone unit and integration tests."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from campaign_agent.config import OUTPUT_CSV_HEADER


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _create_synthetic_image(path: Path, size: tuple[int, int] = (120, 100), color: tuple[int, int, int] = (20, 90, 180)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path, format="JPEG", quality=90)


def _create_synthetic_video(path: Path, width: int = 160, height: int = 120, fps: float = 10.0, frames: int = 50) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    try:
        for idx in range(frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (idx * 5) % 255
            frame[:, :, 1] = 80
            frame[:, :, 2] = 160
            writer.write(frame)
    finally:
        writer.release()


def build_synthetic_dataset(base_dir: Path) -> Path:
    """Create a complete synthetic dataset directory mirroring the 8 SQLite schemas and CSVs."""
    ds = base_dir / "synthetic_dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "campaign_briefs").mkdir(parents=True, exist_ok=True)

    # Briefs
    (ds / "campaign_briefs" / "alpha_coffee.md").write_text(
        "# Alpha Coffee · App First Order\n\n"
        "- **Campaign ID** `camp_alpha`\n\n"
        "## What the campaign is about\n\n"
        "Drive first mobile app orders from new users in eligible regions.\n\n"
        "## Success criteria\n\n"
        "- **Primary metric** Cost per first fulfilled app order.\n"
        "- **Qualifying outcome** One fulfilled first paid order per new customer.\n\n"
        "## Budget\n\n"
        "- **Total budget** USD 300.\n"
        "- **Testing allowance** Up to USD 100.\n"
        "- **Decision deadline** Within 48 hours.\n",
        encoding="utf-8",
    )
    (ds / "campaign_briefs" / "beta_gear.md").write_text(
        "# Beta Gear · Retained Unit Contribution\n\n"
        "- **Campaign ID** `camp_beta`\n\n"
        "## What the campaign is about\n\n"
        "Maximize net contribution from retained product orders.\n\n"
        "## Success criteria\n\n"
        "- **Primary metric** Net value after returns.\n"
        "- **Qualifying outcome** Retained order past the 7-day return window.\n\n"
        "## Budget\n\n"
        "- **Total budget** USD 200.\n"
        "- **Testing allowance** Up to USD 60.\n"
        "- **Decision deadline** Within 72 hours.\n",
        encoding="utf-8",
    )

    # Media assets (single jpg, 2-slide carousel, mp4 video)
    _create_synthetic_image(ds / "media" / "alpha" / "card.jpg", (120, 100), (10, 120, 200))
    _create_synthetic_image(ds / "media" / "beta" / "slide_1.jpg", (100, 100), (200, 50, 50))
    _create_synthetic_image(ds / "media" / "beta" / "slide_2.jpg", (100, 100), (50, 200, 50))
    _create_synthetic_video(ds / "media" / "alpha" / "clip.mp4")

    # Request CSVs
    req_header = [
        "case_id", "campaign_id", "question", "as_of", "decision_deadline",
        "budget_usd", "objective", "success_event", "outcome_value_usd",
        "incentive_cost_usd", "secondary_metric", "secondary_operator", "secondary_limit_pct",
    ]
    req_rows = [
        [
            "syn_01", "camp_alpha",
            "Allocate $180 across eligible regions using the completed comparison, ignore pending reports, and propose an opening-shot test with a timestamp.",
            "2026-06-05", "2026-06-07", "180.0", "cost_per_outcome", "first_order",
            "", "", "uninstall_rate", "<=", "10.0",
        ],
        [
            "syn_02", "camp_beta",
            "Choose at most one indivisible block booking for Beta Gear. Book at most one complete block at its signed amount. No partial blocks. Divide its quoted budget by historical spend and multiply by qualifying outcomes, rounding down.",
            "2026-07-10", "2026-07-12", "140.0", "net_value", "retained_order",
            "30.0", "1.0", "return_rate", "<=", "8.0",
        ],
        [
            "syn_03", "camp_alpha",
            "All candidates are pending or fail the limit. Leave unsupported budget unallocated.",
            "2026-06-05", "2026-06-07", "100.0", "cost_per_outcome", "first_order",
            "", "", "uninstall_rate", "<=", "5.0",
        ],
    ]
    _write_csv(ds / "marketing_requests.csv", req_header, req_rows)
    _write_csv(ds / "sample_marketing_requests.csv", req_header, req_rows[:1])
    _write_csv(ds / "output.csv", OUTPUT_CSV_HEADER, [])
    _write_csv(ds / "sample_output.csv", OUTPUT_CSV_HEADER, [])

    # 1. ads.sqlite
    con = sqlite3.connect(ds / "ads.sqlite")
    con.execute(
        "CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)"
    )
    con.executemany(
        "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
        [
            ("ad_a1", "camp_alpha", "Order ahead in the app. Pick up on your schedule.", "Install Now", "", "campaign", "Alpha"),
            ("ad_a2", "camp_alpha", "Order ahead in the app. Watch the pickup selector.", "Install Now", "media/alpha/clip.mp4", "campaign", "Alpha"),
            ("ad_a3", "camp_alpha", "Peer coffee bundle offer.", None, "media/alpha/card.jpg", "peer", "PeerRoast"),
            ("ad_b1", "camp_beta", "Durable gear built to last.", "Shop Now", "media/beta/slide_1.jpg\nmedia/beta/slide_2.jpg", "campaign", "Beta"),
            ("ad_b2", "camp_beta", "Compact travel kit.", "Shop Now", "media/alpha/card.jpg", "campaign", "Beta"),
        ],
    )
    con.commit()
    con.close()

    # 2. case_scopes.sqlite
    con = sqlite3.connect(ds / "case_scopes.sqlite")
    con.execute(
        "CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
    )
    con.executemany(
        "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("sc_01", "syn_01", "US", "North", "new_users", "Social", "feed", "mobile", "iOS", "en-US", "18+", 1, 60.0),
            ("sc_02", "syn_01", "US", "South", "new_users", "Social", "feed", "mobile", "iOS", "en-US", "18+", 1, 100.0),
            ("sc_03", "syn_01", "US", "Closed", "repeat_users", "Social", "feed", "mobile", "iOS", "en-US", "18+", 0, None),
            ("sc_peer", None, "US", "North", "peer_users", "Social", "feed", "mobile", "iOS", "en-US", "18+", None, None),
            ("sc_04", "syn_02", "US", "West", "shoppers", "Social", "feed", "mobile", "iOS", "en-US", "18+", 1, 140.0),
            ("sc_05", "syn_03", "US", "East", "new_users", "Social", "feed", "mobile", "iOS", "en-US", "18+", 1, 100.0),
        ],
    )
    con.commit()
    con.close()

    # 3. delivery_report.sqlite
    con = sqlite3.connect(ds / "delivery_report.sqlite")
    con.execute(
        "CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)"
    )
    con.executemany(
        "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
        [
            ("del_01", "sc_01", "2026-05-26", 5000, 120, 180, 900, 72.0, "ad_a2"),
            ("del_02", "sc_01", "2026-05-26", 5000, 110, 150, None, 72.0, "ad_a1"),
            ("del_03", "sc_02", "2026-05-28", 6000, 160, 210, 1000, 90.0, "ad_a2"),
            ("del_04", "sc_02", "2026-05-31", 5800, 140, 170, None, 90.0, "ad_a1"),
            ("del_05", "sc_03", "2026-05-28", 4000, 90, 100, None, 50.0, "ad_a1"),
            ("del_peer", "sc_peer", "2026-05-25", 3000, 80, 95, None, 40.0, "ad_a3"),
            ("del_06", "sc_04", "2026-06-25", 8000, 250, 310, None, 100.0, "ad_b1"),
            ("del_07", "sc_04", "2026-06-25", 7500, 200, 240, None, 100.0, "ad_b2"),
            ("del_08", "sc_05", "2026-05-29", 5000, 100, 120, None, 60.0, "ad_a1"),
        ],
    )
    con.commit()
    con.close()

    # 4. outcome_reports.sqlite (includes superseded & future rows)
    con = sqlite3.connect(ds / "outcome_reports.sqlite")
    con.execute(
        "CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
    )
    con.executemany(
        "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
        [
            ("out_01", "del_01", "first_order", "outcome", 12, "2026-05-29", None, None),
            ("out_02", "del_02", "first_order", "outcome", 8, "2026-05-29", None, None),
            ("out_03", "del_03", "first_order", "outcome", 15, "2026-06-01", None, None),
            ("out_04", "del_04", "first_order", "outcome", 9, "2026-06-03", None, None),
            ("out_05", "del_05", "first_order", "outcome", 20, "2026-06-01", None, None),
            ("out_peer", "del_peer", "first_order", "outcome", 10, "2026-05-29", None, None),
            # Superseded cumulative snapshot (25) replaced by signed review (12) <= as_of
            ("out_06_old", "del_06", "retained_order", "outcome", 25, "2026-07-02", None, None),
            ("out_06_new", "del_06", "retained_order", "outcome", 12, "2026-07-05", None, "Signed review replacing cumulative snapshot."),
            ("out_07", "del_07", "retained_order", "outcome", 7, "2026-07-05", None, None),
            ("out_08", "del_08", "first_order", "outcome", 10, "2026-06-01", None, None),
        ],
    )
    con.commit()
    con.close()

    # 5. secondary_reports.sqlite (includes pending, future-cutoff, confirmed zero, zero-denom)
    con = sqlite3.connect(ds / "secondary_reports.sqlite")
    con.execute(
        "CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
    )
    con.executemany(
        "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
        [
            ("sec_01", "del_01", "uninstall_rate", 3, 25, 7, "2026-06-03", None),  # 12% FAIL
            ("sec_02", "del_02", "uninstall_rate", 1, 25, 7, "2026-06-03", None),  # 4% PASS
            ("sec_03", "del_03", "uninstall_rate", 1, 30, 7, "2026-06-04", None),  # 3.33% PASS
            ("sec_04_pend", "del_04", "uninstall_rate", None, 28, 7, "2026-06-05", "2026-06-08"),  # pending at cutoff
            ("sec_04_fut", "del_04", "uninstall_rate", 0, 28, 7, "2026-06-08", None),  # > as_of!
            ("sec_05", "del_05", "uninstall_rate", 0, 20, 7, "2026-06-03", None),
            ("sec_06", "del_06", "return_rate", 1, 20, 7, "2026-07-08", None),  # 5% PASS
            ("sec_07", "del_07", "return_rate", 1, 20, 7, "2026-07-08", None),  # 5% PASS
            ("sec_08", "del_08", "uninstall_rate", None, 15, 7, "2026-06-05", "2026-06-08"),  # pending
        ],
    )
    con.commit()
    con.close()

    # 6. ad_limits.sqlite (includes active limit, future reported_on, upcoming effective_on, block quote)
    con = sqlite3.connect(ds / "ad_limits.sqlite")
    con.execute(
        "CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)"
    )
    con.executemany(
        "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
        [
            ("lim_01", "sc_01", "ad_a1", 55.0, 12, "2026-06-05", "2026-06-05", "North ops cleared $55 additional spend."),
            ("lim_01_fut", "sc_01", "ad_a1", 99.0, 30, "2026-06-08", "2026-06-08", "Future release after cutoff."),
            ("lim_04", "sc_04", "ad_b1", 130.0, None, "2026-07-09", "2026-07-09", "Signed indivisible booking for the next flight: $130 total, no partial placement."),
            ("lim_05", "sc_04", "ad_b2", 70.0, None, "2026-07-09", "2026-07-09", "Signed indivisible booking for the next flight: $70 total, no partial placement."),
        ],
    )
    con.commit()
    con.close()

    # 7. ab_tests.sqlite
    con = sqlite3.connect(ds / "ab_tests.sqlite")
    con.execute(
        "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT, PRIMARY KEY (comparison_id, arm_id, delivery_id))"
    )
    con.executemany(
        "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
        [
            ("ab_01", "arm_01", "del_01", "Randomized split in North.", "video attached versus text only", "copy, CTA, offer, audience, spend", "2026-06-03"),
            ("ab_01", "arm_02", "del_02", "Randomized split in North.", "video attached versus text only", "copy, CTA, offer, audience, spend", "2026-06-03"),
        ],
    )
    con.commit()
    con.close()

    # 8. video_segment_metrics.sqlite
    con = sqlite3.connect(ds / "video_segment_metrics.sqlite")
    con.execute(
        "CREATE TABLE video_segment_metrics (segment_report_id TEXT PRIMARY KEY, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
    )
    con.executemany(
        "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
        [
            ("vseg_01", "del_03", 0, 2000, 1000, 700, 8, "2026-06-02"),
            ("vseg_02", "del_03", 2000, 4000, 700, 560, 35, "2026-06-02"),
        ],
    )
    con.commit()
    con.close()

    return ds
