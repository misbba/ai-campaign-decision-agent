"""#9 Evidence citation registry and structured case trace generator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from campaign_agent.tools.data_loader import CaseBundle


class EvidenceRef(BaseModel):
    """Grounded citation entry matching output.csv evidence_refs_json."""

    source_id: str
    detail: str


class TraceStep(BaseModel):
    """Single deterministic or LLM reasoning step inside a case trace."""

    step: str
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class CaseTrace(BaseModel):
    """Complete audit trace for a single scored or sample marketing request."""

    case_id: str
    campaign_id: str
    as_of: str
    mode: str
    timestamp_utc: str
    steps: list[TraceStep] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)


class EvidenceRegistry:
    """Tracks valid source IDs from a CaseBundle and prevents invented citations."""

    def __init__(self, bundle: CaseBundle) -> None:
        self.valid_ids: set[str] = {
            bundle.request.case_id,
            bundle.brief.campaign_id,
        }
        self.valid_ids.update(s.scope_id for s in bundle.scopes)
        self.valid_ids.update(bundle.referenced_scopes.keys())
        self.valid_ids.update(bundle.ads.keys())
        for d in bundle.deliveries + bundle.referenced_deliveries + bundle.peer_deliveries:
            self.valid_ids.add(d.delivery_id)
        for reps in bundle.outcome_reports.values():
            for r in reps:
                self.valid_ids.add(r.latest.report_id)
        for reps in bundle.secondary_reports.values():
            for r in reps:
                self.valid_ids.add(r.latest.report_id)
        for lim in bundle.ad_limits.values():
            if lim.active is not None:
                self.valid_ids.add(lim.active.limit_id)
            for up in lim.upcoming:
                self.valid_ids.add(up.limit_id)
        self.valid_ids.update(bundle.ab_tests.keys())
        for segs in bundle.video_segments.values():
            for seg in segs:
                self.valid_ids.add(seg.segment_report_id)

        self._refs: dict[str, str] = {}

    def add(self, source_id: str, detail: str) -> None:
        """Record a citation, raising ValueError if source_id is not present in CaseBundle."""
        if source_id not in self.valid_ids:
            raise ValueError(f"Ungrounded source_id '{source_id}' not present in CaseBundle.")
        clean_detail = detail.strip()
        if source_id not in self._refs:
            self._refs[source_id] = clean_detail

    def add_if_valid(self, source_id: str | None, detail: str) -> bool:
        """Record a citation only if source_id exists in CaseBundle."""
        if source_id and source_id in self.valid_ids:
            self.add(source_id, detail)
            return True
        return False

    def list_refs(self) -> list[EvidenceRef]:
        """Return ordered EvidenceRef list."""
        return [EvidenceRef(source_id=sid, detail=det) for sid, det in self._refs.items()]


def build_trace(
    bundle: CaseBundle,
    mode: str,
    steps: list[TraceStep],
    evidence_refs: list[EvidenceRef],
    llm_calls: list[dict[str, Any]] | None = None,
    validation_errors: list[str] | None = None,
) -> CaseTrace:
    """Build a timestamped CaseTrace object."""
    return CaseTrace(
        case_id=bundle.request.case_id,
        campaign_id=bundle.request.campaign_id,
        as_of=bundle.request.as_of,
        mode=mode,
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        steps=steps,
        evidence_refs=evidence_refs,
        llm_calls=llm_calls or [],
        validation_errors=validation_errors or [],
    )


def save_trace(trace: CaseTrace, out_dir: Path) -> Path:
    """Persist a CaseTrace as compact UTF-8 JSON under out_dir/{case_id}.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{trace.case_id}.json"
    path.write_text(json.dumps(trace.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
