"""Central configuration, filesystem paths, and environment variable helpers."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PACKAGE_DIR: Path = Path(__file__).resolve().parent
CODE_DIR: Path = PACKAGE_DIR.parent
REPO_ROOT: Path = CODE_DIR
DATASET_DIR: Path = Path(os.environ.get("ORCHESTRATE_DATASET_DIR", REPO_ROOT / "dataset")).resolve()
CAMPAIGN_BRIEFS_DIR: Path = DATASET_DIR / "campaign_briefs"
MEDIA_DIR: Path = DATASET_DIR / "media"
EVALUATION_DIR: Path = REPO_ROOT / "evaluation"
TRACES_DIR: Path = EVALUATION_DIR / "traces"
CACHE_DIR: Path = REPO_ROOT / "cache"
DEFAULT_OUTPUT_CSV: Path = REPO_ROOT / "output.csv"

SQLITE_DB_FILES: dict[str, str] = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}

OUTPUT_CSV_HEADER: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def load_local_env() -> None:
    """Load environment variables from project .env without overwriting OS vars."""
    for candidate in dict.fromkeys((REPO_ROOT / ".env", CODE_DIR / ".env")):
        if candidate.is_file():
            load_dotenv(dotenv_path=candidate, override=False)


def get_gemini_api_key() -> str | None:
    """Return GEMINI_API_KEY (or GOOGLE_API_KEY fallback) if configured, else None."""
    load_local_env()
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(var, "").strip()
        if val:
            return val
    return None


def get_gemini_model() -> str:
    """Return configured primary Gemini model name."""
    load_local_env()
    return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"


def get_gemini_media_model() -> str:
    """Return configured multimodal Gemini model name."""
    load_local_env()
    return os.environ.get("GEMINI_MEDIA_MODEL", get_gemini_model()).strip() or get_gemini_model()
