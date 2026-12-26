"""Read-only CSV, campaign brief, media, and SQLite data access layer with strict as_of cutoffs."""

from __future__ import annotations

import csv
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Callable, Literal, TypeVar

from pydantic import BaseModel, Field

from campaign_agent.config import (
    CAMPAIGN_BRIEFS_DIR,
    DATASET_DIR,
    OUTPUT_CSV_HEADER,
    SQLITE_DB_FILES,
)

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------


class MarketingRequest(BaseModel):
    """Single row from marketing_requests.csv or sample_marketing_requests.csv."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
    success_event: str
    outcome_value_usd: float | None = None
    incentive_cost_usd: float | None = None
    secondary_metric: str
    secondary_operator: Literal["<=", ">="]
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    """Parsed campaign brief markdown file."""

    campaign_id: str
    title: str
    file_name: str
    file_path: Path
    about: str
    primary_metric_desc: str
    qualifying_outcome_desc: str
    total_budget_desc: str
    testing_allowance_desc: str
    decision_deadline_desc: str
    raw_markdown: str


class AdVariant(BaseModel):
    """Creative record from ads.sqlite with normalized multi-path media list."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    media_path_raw: str = ""
    media_files: list[Path] = Field(default_factory=list)
    media_kind: Literal["text_only", "image", "carousel", "video"]
    ad_source: Literal["campaign", "peer"]
    brand: str


class CaseScope(BaseModel):
    """Scope/placement row from case_scopes.sqlite."""

    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_usd: float | None = None


class DeliveryRecord(BaseModel):
    """Delivery performance row from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_usd: float
    ad_id: str


class OutcomeReport(BaseModel):
    """Single snapshot row from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class ResolvedOutcomeReport(BaseModel):
    """Cutoff-resolved outcome/funnel report for a (delivery_id, event)."""

    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    status: Literal["confirmed", "pending", "unavailable"]
    count: int | None = None
    latest: OutcomeReport
    superseded: list[OutcomeReport] = Field(default_factory=list)
    excluded_future_count: int = 0


class SecondaryReport(BaseModel):
    """Single snapshot row from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int | None = None
    window_days: int
    reported_on: str
    settles_on: str | None = None


class ResolvedSecondaryReport(BaseModel):
    """Cutoff-resolved secondary metric report for a (delivery_id, metric)."""

    delivery_id: str
    metric: str
    status: Literal["confirmed", "pending", "unavailable"]
    value_pct: float | None = None
    rate_exact: float | None = None
    numerator: int | None = None
    denominator: int | None = None
    latest: SecondaryReport
    superseded: list[SecondaryReport] = Field(default_factory=list)
    excluded_future_count: int = 0


class AdLimit(BaseModel):
    """Single row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class ResolvedAdLimit(BaseModel):
    """Cutoff-resolved active, superseded, and upcoming ad limits for a (scope_id, ad_id)."""

    scope_id: str
    ad_id: str
    active: AdLimit | None = None
    superseded_active: list[AdLimit] = Field(default_factory=list)
    upcoming: list[AdLimit] = Field(default_factory=list)
    excluded_future_reported_count: int = 0


class AbTestArmRow(BaseModel):
    """Single row from ab_tests.sqlite."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class AbTestComparison(BaseModel):
    """Grouped A/B test comparison across its arms and deliveries."""

    comparison_id: str
    rows: list[AbTestArmRow]
    arms: dict[str, list[AbTestArmRow]]


class VideoSegmentMetric(BaseModel):
    """Single row from video_segment_metrics.sqlite with derived engagement metrics."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    duration_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    cta_clicks_per_100_starts: float | None = None
    completion_rate_pct: float | None = None
    reported_on: str


class CaseBundle(BaseModel):
    """Complete, as_of-filtered evidence bundle for one marketing request."""

    request: MarketingRequest
    brief: CampaignBrief
    scopes: list[CaseScope]
    deliveries: list[DeliveryRecord]
    referenced_deliveries: list[DeliveryRecord] = Field(default_factory=list)
    referenced_scopes: dict[str, CaseScope] = Field(default_factory=dict)
    peer_deliveries: list[DeliveryRecord] = Field(default_factory=list)
    ads: dict[str, AdVariant]
    outcome_reports: dict[str, list[ResolvedOutcomeReport]]
    secondary_reports: dict[str, list[ResolvedSecondaryReport]]
    ad_limits: dict[str, ResolvedAdLimit]
    ab_tests: dict[str, AbTestComparison]
    video_segments: dict[str, list[VideoSegmentMetric]]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    stripped = raw.strip()
    return float(stripped) if stripped else None


def _classify_media(paths: list[Path]) -> Literal["text_only", "image", "carousel", "video"]:
    if not paths:
        return "text_only"
    if len(paths) > 1:
        return "carousel"
    if paths[0].suffix.lower() == ".mp4":
        return "video"
    return "image"


def _resolve_latest_by_cutoff(
    rows: list[T],
    as_of: str,
    group_key: Callable[[T], tuple[str, str]],
    sort_key: Callable[[T], tuple[str, str]],
    reported_on_fn: Callable[[T], str],
) -> dict[tuple[str, str], tuple[T, list[T], int]]:
    """Group rows by key, filter reported_on <= as_of, and pick the latest snapshot."""
    grouped: dict[tuple[str, str], list[T]] = {}
    for row in rows:
        grouped.setdefault(group_key(row), []).append(row)

    resolved: dict[tuple[str, str], tuple[T, list[T], int]] = {}
    for key, items in grouped.items():
        visible = sorted(
            (r for r in items if reported_on_fn(r) <= as_of),
            key=sort_key,
        )
        future_count = sum(1 for r in items if reported_on_fn(r) > as_of)
        if not visible:
            continue
        resolved[key] = (visible[-1], visible[:-1], future_count)
    return resolved


def _extract_brief_sections(raw_markdown: str, file_path: Path) -> CampaignBrief:
    lines = raw_markdown.splitlines()
    title = next((ln.lstrip("# ").strip() for ln in lines if ln.startswith("# ")), file_path.stem)
    cid_match = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", raw_markdown)
    if not cid_match:
        raise ValueError(f"Missing Campaign ID in brief {file_path}")
    campaign_id = cid_match.group(1).strip()

    def _bullet(label: str) -> str:
        pat = rf"-\s+\*\*{re.escape(label)}\*\*\s+(.+)"
        m = re.search(pat, raw_markdown)
        return m.group(1).strip() if m else ""

    about_match = re.search(
        r"## What the campaign is about\s+(.*?)(?=\n## |\Z)",
        raw_markdown,
        flags=re.DOTALL,
    )
    about = about_match.group(1).strip() if about_match else ""

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        file_name=file_path.name,
        file_path=file_path,
        about=about,
        primary_metric_desc=_bullet("Primary metric"),
        qualifying_outcome_desc=_bullet("Qualifying outcome"),
        total_budget_desc=_bullet("Total budget"),
        testing_allowance_desc=_bullet("Testing allowance"),
        decision_deadline_desc=_bullet("Decision deadline"),
        raw_markdown=raw_markdown,
    )


# ---------------------------------------------------------------------------
# Read-Only Dataset Repository
# ---------------------------------------------------------------------------


class DatasetRepository:
    """Thread-safe read-only gateway to all hackathon CSVs, briefs, media, and SQLite DBs."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.briefs_dir = self.dataset_dir / "campaign_briefs"
        if self.dataset_dir == DATASET_DIR:
            self.briefs_dir = CAMPAIGN_BRIEFS_DIR
        self._connections: dict[str, sqlite3.Connection] = {}
        self._briefs_cache: dict[str, CampaignBrief] | None = None
        self._ads_cache: dict[str, AdVariant] | None = None

    def __enter__(self) -> DatasetRepository:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close all open read-only SQLite connections."""
        for con in self._connections.values():
            con.close()
        self._connections.clear()

    def _conn(self, db_key: str) -> sqlite3.Connection:
        if db_key not in SQLITE_DB_FILES:
            raise KeyError(f"Unknown SQLite DB key: {db_key}")
        if db_key not in self._connections:
            db_path = self.dataset_dir / SQLITE_DB_FILES[db_key]
            if not db_path.is_file():
                raise FileNotFoundError(f"SQLite database not found: {db_path}")
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            con = sqlite3.connect(uri, uri=True, check_same_thread=False)
            con.row_factory = sqlite3.Row
            self._connections[db_key] = con
        return self._connections[db_key]

    def verify_connections(self) -> dict[str, Any]:
        """Verify all 8 SQLite databases, CSVs, briefs, and media files are readable and intact."""
        db_counts: dict[str, dict[str, int]] = {}
        for db_key in SQLITE_DB_FILES:
            con = self._conn(db_key)
            tables = con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
            db_counts[db_key] = {}
            for row in tables:
                tname = row["name"]
                cnt = con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                db_counts[db_key][tname] = int(cnt)

        header = self.get_output_header()
        scored = self.load_requests("scored")
        sample = self.load_requests("sample")
        sample_out = self.load_sample_outputs()
        briefs = self.load_campaign_briefs()
        ads = self.load_all_ads()

        missing_media: list[str] = []
        for ad in ads.values():
            for mf in ad.media_files:
                if not mf.is_file():
                    missing_media.append(f"{ad.ad_id}:{mf}")

        return {
            "sqlite_tables": db_counts,
            "output_header_matches": header == OUTPUT_CSV_HEADER,
            "scored_requests_count": len(scored),
            "sample_requests_count": len(sample),
            "sample_outputs_count": len(sample_out),
            "campaign_briefs_count": len(briefs),
            "ads_count": len(ads),
            "missing_media_files": missing_media,
        }

    # --- CSV Readers ---

    def get_output_header(self) -> list[str]:
        """Read and return the header row from dataset/output.csv."""
        path = self.dataset_dir / "output.csv"
        with path.open("r", encoding="utf-8", newline="") as f:
            return next(csv.reader(f))

    def load_requests(
        self,
        source: Literal["scored", "sample"] | Path = "scored",
    ) -> list[MarketingRequest]:
        """Load marketing requests from scored, sample, or a custom CSV path."""
        if source == "scored":
            path = self.dataset_dir / "marketing_requests.csv"
        elif source == "sample":
            path = self.dataset_dir / "sample_marketing_requests.csv"
        else:
            path = Path(source)

        requests: list[MarketingRequest] = []
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                requests.append(
                    MarketingRequest(
                        case_id=row["case_id"],
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=row["as_of"],
                        decision_deadline=row["decision_deadline"],
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"],  # type: ignore[arg-type]
                        success_event=row["success_event"],
                        outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
                )
        return requests

    def get_request(
        self,
        case_id: str,
        source: Literal["scored", "sample"] | Path = "scored",
    ) -> MarketingRequest:
        """Fetch a single MarketingRequest by case_id."""
        for req in self.load_requests(source):
            if req.case_id == case_id:
                return req
        raise KeyError(f"case_id '{case_id}' not found in {source}")

    def load_sample_outputs(self) -> list[dict[str, Any]]:
        """Load dataset/sample_output.csv and parse all _json columns."""
        path = self.dataset_dir / "sample_output.csv"
        rows: list[dict[str, Any]] = []
        json_cols = (
            "allocations_json",
            "decision_metrics_json",
            "creative_recommendations_json",
            "comparisons_json",
            "evidence_refs_json",
        )
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                parsed: dict[str, Any] = {
                    "case_id": row["case_id"],
                    "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
                    "rationale": row["rationale"],
                }
                for col in json_cols:
                    parsed[col] = json.loads(row[col])
                rows.append(parsed)
        return rows

    # --- Campaign Briefs ---

    def load_campaign_briefs(self) -> dict[str, CampaignBrief]:
        """Load and cache all markdown campaign briefs indexed by campaign_id."""
        if self._briefs_cache is None:
            briefs: dict[str, CampaignBrief] = {}
            for path in sorted(self.briefs_dir.glob("*.md")):
                brief = _extract_brief_sections(path.read_text(encoding="utf-8"), path)
                briefs[brief.campaign_id] = brief
            self._briefs_cache = briefs
        return self._briefs_cache

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Return the CampaignBrief for campaign_id."""
        briefs = self.load_campaign_briefs()
        if campaign_id not in briefs:
            raise KeyError(f"Campaign brief not found for '{campaign_id}'")
        return briefs[campaign_id]

    # --- Ads & Media ---

    def load_all_ads(self) -> dict[str, AdVariant]:
        """Load and cache all ad variants from ads.sqlite with split carousel media paths."""
        if self._ads_cache is None:
            con = self._conn("ads")
            ads: dict[str, AdVariant] = {}
            for row in con.execute("SELECT * FROM ads"):
                raw_mp = row["media_path"] or ""
                rel_paths = [p.strip() for p in raw_mp.splitlines() if p.strip()]
                abs_paths = [self.dataset_dir / rp for rp in rel_paths]
                ads[row["ad_id"]] = AdVariant(
                    ad_id=row["ad_id"],
                    campaign_id=row["campaign_id"],
                    ad_copy=row["ad_copy"],
                    cta=row["cta"],
                    media_path_raw=raw_mp,
                    media_files=abs_paths,
                    media_kind=_classify_media(abs_paths),
                    ad_source=row["ad_source"],
                    brand=row["brand"],
                )
            self._ads_cache = ads
        return self._ads_cache

    def get_ad(self, ad_id: str) -> AdVariant:
        """Return an AdVariant by ad_id."""
        ads = self.load_all_ads()
        if ad_id not in ads:
            raise KeyError(f"Ad '{ad_id}' not found")
        return ads[ad_id]

    def get_ads_for_campaign(
        self,
        campaign_id: str,
        ad_source: Literal["campaign", "peer"] | None = None,
    ) -> list[AdVariant]:
        """Return all ads belonging to campaign_id, optionally filtered by ad_source."""
        return [
            ad
            for ad in self.load_all_ads().values()
            if ad.campaign_id == campaign_id and (ad_source is None or ad.ad_source == ad_source)
        ]

    # --- Scopes & Deliveries ---

    def get_case_scopes(self, case_id: str) -> list[CaseScope]:
        """Return all scopes attached to case_id."""
        con = self._conn("case_scopes")
        rows = con.execute(
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        ).fetchall()
        return [CaseScope(**dict(r)) for r in rows]

    def get_scope(self, scope_id: str) -> CaseScope:
        """Return a single CaseScope by scope_id (including null-case_id peer scopes)."""
        con = self._conn("case_scopes")
        row = con.execute(
            "SELECT * FROM case_scopes WHERE scope_id = ?",
            (scope_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Scope '{scope_id}' not found")
        return CaseScope(**dict(row))

    def get_deliveries_for_scopes(
        self,
        scope_ids: list[str],
        as_of: str,
    ) -> list[DeliveryRecord]:
        """Return deliveries for scope_ids with delivery_date <= as_of."""
        if not scope_ids:
            return []
        con = self._conn("delivery_report")
        ph = ",".join("?" * len(scope_ids))
        rows = con.execute(
            f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
            (*scope_ids, as_of),
        ).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def get_delivery(
        self,
        delivery_id: str,
        as_of: str | None = None,
    ) -> DeliveryRecord:
        """Fetch a single delivery by delivery_id, optionally enforcing delivery_date <= as_of."""
        con = self._conn("delivery_report")
        row = con.execute(
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        ).fetchone()
        if not row:
            raise KeyError(f"Delivery '{delivery_id}' not found")
        rec = DeliveryRecord(**dict(row))
        if as_of is not None and rec.delivery_date > as_of:
            raise ValueError(
                f"Delivery '{delivery_id}' has delivery_date {rec.delivery_date} > as_of {as_of}"
            )
        return rec

    def get_peer_deliveries_for_campaign(
        self,
        campaign_id: str,
        as_of: str,
    ) -> list[DeliveryRecord]:
        """Return deliveries (<= as_of) for peer ads associated with campaign_id."""
        peer_ads = self.get_ads_for_campaign(campaign_id, ad_source="peer")
        if not peer_ads:
            return []
        ad_ids = [ad.ad_id for ad in peer_ads]
        con = self._conn("delivery_report")
        ph = ",".join("?" * len(ad_ids))
        rows = con.execute(
            f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
            (*ad_ids, as_of),
        ).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    # --- Cutoff-Resolved Reports & Limits ---

    def get_resolved_outcome_reports(
        self,
        delivery_ids: list[str],
        as_of: str,
    ) -> dict[str, list[ResolvedOutcomeReport]]:
        """Resolve latest outcome/funnel reports (reported_on <= as_of) per delivery_id."""
        if not delivery_ids:
            return {}
        con = self._conn("outcome_reports")
        ph = ",".join("?" * len(delivery_ids))
        raw = [
            OutcomeReport(**dict(r))
            for r in con.execute(
                f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph})",
                delivery_ids,
            ).fetchall()
        ]
        resolved_map = _resolve_latest_by_cutoff(
            raw,
            as_of=as_of,
            group_key=lambda r: (r.delivery_id, r.event),
            sort_key=lambda r: (r.reported_on, r.report_id),
            reported_on_fn=lambda r: r.reported_on,
        )
        by_delivery: dict[str, list[ResolvedOutcomeReport]] = {d: [] for d in delivery_ids}
        for (did, ev), (latest, superseded, future_cnt) in sorted(resolved_map.items()):
            if latest.count is not None:
                status: Literal["confirmed", "pending", "unavailable"] = "confirmed"
            elif latest.settles_on is not None:
                status = "pending"
            else:
                status = "unavailable"
            by_delivery[did].append(
                ResolvedOutcomeReport(
                    delivery_id=did,
                    event=ev,
                    stage=latest.stage,
                    status=status,
                    count=latest.count,
                    latest=latest,
                    superseded=superseded,
                    excluded_future_count=future_cnt,
                )
            )
        return by_delivery

    def get_resolved_secondary_reports(
        self,
        delivery_ids: list[str],
        as_of: str,
    ) -> dict[str, list[ResolvedSecondaryReport]]:
        """Resolve latest secondary reports (reported_on <= as_of) per delivery_id."""
        if not delivery_ids:
            return {}
        con = self._conn("secondary_reports")
        ph = ",".join("?" * len(delivery_ids))
        raw = [
            SecondaryReport(**dict(r))
            for r in con.execute(
                f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph})",
                delivery_ids,
            ).fetchall()
        ]
        resolved_map = _resolve_latest_by_cutoff(
            raw,
            as_of=as_of,
            group_key=lambda r: (r.delivery_id, r.metric),
            sort_key=lambda r: (r.reported_on, r.report_id),
            reported_on_fn=lambda r: r.reported_on,
        )
        by_delivery: dict[str, list[ResolvedSecondaryReport]] = {d: [] for d in delivery_ids}
        for (did, metric), (latest, superseded, future_cnt) in sorted(resolved_map.items()):
            if latest.numerator is None:
                status: Literal["confirmed", "pending", "unavailable"] = (
                    "pending" if latest.settles_on is not None else "unavailable"
                )
                value_pct = None
                rate_exact = None
            elif latest.denominator is None or latest.denominator == 0:
                status = "unavailable"
                value_pct = None
                rate_exact = None
            else:
                status = "confirmed"
                rate_exact = latest.numerator / latest.denominator
                value_pct = round(rate_exact * 100.0, 2)

            by_delivery[did].append(
                ResolvedSecondaryReport(
                    delivery_id=did,
                    metric=metric,
                    status=status,
                    value_pct=value_pct,
                    rate_exact=rate_exact,
                    numerator=latest.numerator,
                    denominator=latest.denominator,
                    latest=latest,
                    superseded=superseded,
                    excluded_future_count=future_cnt,
                )
            )
        return by_delivery

    def get_resolved_ad_limits(
        self,
        scope_ids: list[str],
        as_of: str,
    ) -> dict[str, ResolvedAdLimit]:
        """Resolve active (effective_on <= as_of & reported_on <= as_of) and upcoming ad limits.

        Returned dict is keyed by "{scope_id}:{ad_id}".
        """
        if not scope_ids:
            return {}
        con = self._conn("ad_limits")
        ph = ",".join("?" * len(scope_ids))
        raw = [
            AdLimit(**dict(r))
            for r in con.execute(
                f"SELECT * FROM ad_limits WHERE scope_id IN ({ph})",
                scope_ids,
            ).fetchall()
        ]
        grouped: dict[tuple[str, str], list[AdLimit]] = {}
        for row in raw:
            grouped.setdefault((row.scope_id, row.ad_id), []).append(row)

        resolved: dict[str, ResolvedAdLimit] = {}
        for (sid, aid), items in sorted(grouped.items()):
            visible = [r for r in items if r.reported_on <= as_of]
            future_reported_cnt = sum(1 for r in items if r.reported_on > as_of)
            active_rows = sorted(
                (r for r in visible if r.effective_on <= as_of),
                key=lambda r: (r.effective_on, r.reported_on, r.limit_id),
            )
            upcoming_rows = sorted(
                (r for r in visible if r.effective_on > as_of),
                key=lambda r: (r.effective_on, r.reported_on, r.limit_id),
            )
            if not active_rows and not upcoming_rows:
                continue
            resolved[f"{sid}:{aid}"] = ResolvedAdLimit(
                scope_id=sid,
                ad_id=aid,
                active=active_rows[-1] if active_rows else None,
                superseded_active=active_rows[:-1],
                upcoming=upcoming_rows,
                excluded_future_reported_count=future_reported_cnt,
            )
        return resolved

    def get_ab_tests_for_deliveries(
        self,
        delivery_ids: list[str],
        as_of: str,
    ) -> dict[str, AbTestComparison]:
        """Return complete A/B test comparisons (reported_on <= as_of) touching delivery_ids."""
        if not delivery_ids:
            return {}
        con = self._conn("ab_tests")
        ph = ",".join("?" * len(delivery_ids))
        comp_ids = [
            r["comparison_id"]
            for r in con.execute(
                f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                (*delivery_ids, as_of),
            ).fetchall()
        ]
        if not comp_ids:
            return {}
        cph = ",".join("?" * len(comp_ids))
        all_rows = [
            AbTestArmRow(**dict(r))
            for r in con.execute(
                f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                (*comp_ids, as_of),
            ).fetchall()
        ]
        grouped: dict[str, list[AbTestArmRow]] = {}
        for row in all_rows:
            grouped.setdefault(row.comparison_id, []).append(row)

        comparisons: dict[str, AbTestComparison] = {}
        for cid, rows in grouped.items():
            arms: dict[str, list[AbTestArmRow]] = {}
            for row in rows:
                arms.setdefault(row.arm_id, []).append(row)
            comparisons[cid] = AbTestComparison(
                comparison_id=cid,
                rows=rows,
                arms=arms,
            )
        return comparisons

    def get_video_segments(
        self,
        delivery_ids: list[str],
        as_of: str,
    ) -> dict[str, list[VideoSegmentMetric]]:
        """Return ordered video segment metrics (reported_on <= as_of) per delivery_id."""
        if not delivery_ids:
            return {}
        con = self._conn("video_segment_metrics")
        ph = ",".join("?" * len(delivery_ids))
        rows = con.execute(
            f"""
            SELECT * FROM video_segment_metrics
            WHERE delivery_id IN ({ph}) AND reported_on <= ?
            ORDER BY delivery_id, segment_start_ms, segment_end_ms
            """,
            (*delivery_ids, as_of),
        ).fetchall()

        by_delivery: dict[str, list[VideoSegmentMetric]] = {}
        for r in rows:
            starts = int(r["playbacks_at_start"])
            ends = int(r["playbacks_at_end"])
            cta = r["cta_clicks"]
            cta_rate = round((cta * 100.0) / starts, 2) if (cta is not None and starts > 0) else None
            comp_rate = round((ends * 100.0) / starts, 2) if starts > 0 else None
            seg = VideoSegmentMetric(
                segment_report_id=r["segment_report_id"],
                delivery_id=r["delivery_id"],
                segment_start_ms=int(r["segment_start_ms"]),
                segment_end_ms=int(r["segment_end_ms"]),
                duration_ms=int(r["segment_end_ms"]) - int(r["segment_start_ms"]),
                playbacks_at_start=starts,
                playbacks_at_end=ends,
                cta_clicks=cta,
                cta_clicks_per_100_starts=cta_rate,
                completion_rate_pct=comp_rate,
                reported_on=r["reported_on"],
            )
            by_delivery.setdefault(seg.delivery_id, []).append(seg)
        return by_delivery

    # --- Unified Case Bundle ---

    def load_case_bundle(
        self,
        case_id: str,
        source: Literal["scored", "sample"] | Path = "scored",
    ) -> CaseBundle:
        """Assemble the complete, cutoff-enforced CaseBundle for a single marketing request."""
        req = self.get_request(case_id, source=source)
        as_of = req.as_of
        brief = self.get_campaign_brief(req.campaign_id)
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s.scope_id for s in scopes]
        scope_id_set = set(scope_ids)

        deliveries = self.get_deliveries_for_scopes(scope_ids, as_of=as_of)
        delivery_ids_seen = {d.delivery_id for d in deliveries}

        # Include any deliveries explicitly cited in the request question (e.g. peer/reference extracts)
        referenced_deliveries: list[DeliveryRecord] = []
        referenced_scopes: dict[str, CaseScope] = {}
        for did in sorted(set(re.findall(r"\bdelivery_\d+\b", req.question))):
            if did not in delivery_ids_seen:
                drec = self.get_delivery(did, as_of=as_of)
                referenced_deliveries.append(drec)
                delivery_ids_seen.add(did)
                if drec.scope_id not in scope_id_set and drec.scope_id not in referenced_scopes:
                    referenced_scopes[drec.scope_id] = self.get_scope(drec.scope_id)

        # Include peer deliveries for this campaign (excluding duplicates already included)
        peer_deliveries: list[DeliveryRecord] = []
        for pd in self.get_peer_deliveries_for_campaign(req.campaign_id, as_of=as_of):
            if pd.delivery_id not in delivery_ids_seen:
                peer_deliveries.append(pd)
                delivery_ids_seen.add(pd.delivery_id)
                if pd.scope_id not in scope_id_set and pd.scope_id not in referenced_scopes:
                    referenced_scopes[pd.scope_id] = self.get_scope(pd.scope_id)

        # Resolve A/B tests across primary and referenced deliveries, pulling sibling arm deliveries if needed
        ab_tests = self.get_ab_tests_for_deliveries(
            [d.delivery_id for d in deliveries + referenced_deliveries],
            as_of=as_of,
        )
        for comp in ab_tests.values():
            for row in comp.rows:
                if row.delivery_id not in delivery_ids_seen:
                    extra_del = self.get_delivery(row.delivery_id, as_of=as_of)
                    referenced_deliveries.append(extra_del)
                    delivery_ids_seen.add(row.delivery_id)
                    if extra_del.scope_id not in scope_id_set and extra_del.scope_id not in referenced_scopes:
                        referenced_scopes[extra_del.scope_id] = self.get_scope(extra_del.scope_id)

        all_deliveries = deliveries + referenced_deliveries + peer_deliveries
        all_delivery_ids = [d.delivery_id for d in all_deliveries]

        # Collect all relevant ads (campaign ads, peer ads, delivery ads, question-mentioned ads)
        ads_map: dict[str, AdVariant] = {}
        for ad in self.get_ads_for_campaign(req.campaign_id):
            ads_map[ad.ad_id] = ad
        for d in all_deliveries:
            if d.ad_id not in ads_map:
                ads_map[d.ad_id] = self.get_ad(d.ad_id)
        for aid in sorted(set(re.findall(r"\bad_\d+\b", req.question))):
            if aid not in ads_map:
                try:
                    ads_map[aid] = self.get_ad(aid)
                except KeyError:
                    pass

        outcome_reports = self.get_resolved_outcome_reports(all_delivery_ids, as_of=as_of)
        secondary_reports = self.get_resolved_secondary_reports(all_delivery_ids, as_of=as_of)
        ad_limits = self.get_resolved_ad_limits(scope_ids, as_of=as_of)
        video_segments = self.get_video_segments(all_delivery_ids, as_of=as_of)

        return CaseBundle(
            request=req,
            brief=brief,
            scopes=scopes,
            deliveries=deliveries,
            referenced_deliveries=referenced_deliveries,
            referenced_scopes=referenced_scopes,
            peer_deliveries=peer_deliveries,
            ads=ads_map,
            outcome_reports=outcome_reports,
            secondary_reports=secondary_reports,
            ad_limits=ad_limits,
            ab_tests=ab_tests,
            video_segments=video_segments,
        )
