"""CLI entry point for running CampaignPlannerAgent across marketing requests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Literal

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.agent import CampaignPlannerAgent
from campaign_agent.config import (
    DATASET_DIR,
    DEFAULT_OUTPUT_CSV,
    OUTPUT_CSV_HEADER,
    TRACES_DIR,
)
from campaign_agent.gemini_client import GeminiClient
from campaign_agent.tools.data_loader import DatasetRepository
from campaign_agent.tools.trace_tool import save_trace


def run_pipeline(
    source: Literal["scored", "sample"] = "scored",
    dataset_dir: Path = DATASET_DIR,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    traces_dir: Path = TRACES_DIR,
    case_id: str | None = None,
    offline: bool = False,
    inspect_media: bool = True,
    dry_run: bool = False,
) -> dict[str, object]:
    """Execute CampaignPlannerAgent over requested cases and optionally write output.csv."""
    gemini = GeminiClient(api_key="" if offline else None)
    rows: list[dict[str, str]] = []

    with DatasetRepository(dataset_dir=dataset_dir) as repo:
        agent = CampaignPlannerAgent(repo=repo, gemini_client=gemini, use_llm=not offline)
        requests = repo.load_requests(source)
        if case_id is not None:
            requests = [r for r in requests if r.case_id == case_id]
            if not requests:
                raise KeyError(f"case_id '{case_id}' not found in {source}")

        for req in requests:
            bundle = repo.load_case_bundle(req.case_id, source=source)
            plan = agent.plan_case(bundle, inspect_media=inspect_media)
            rows.append(plan.to_csv_row())
            if not dry_run:
                save_trace(plan.trace, traces_dir)

    if not dry_run:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=OUTPUT_CSV_HEADER,
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)

    return {
        "cases_processed": len(rows),
        "mode": "offline_deterministic" if not agent.use_llm else "gemini_assisted",
        "output_csv": None if dry_run else str(output_csv),
        "traces_dir": None if dry_run else str(traces_dir),
        "llm_calls": len(gemini.usage_records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the HackerRank Orchestrate December 2026 campaign planning agent."
    )
    parser.add_argument("--source", choices=("scored", "sample"), default="scored")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--traces-dir", type=Path, default=TRACES_DIR)
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--offline", action="store_true", help="Force offline deterministic mode.")
    parser.add_argument("--no-media", action="store_true", help="Skip OpenCV/Pillow media extraction.")
    parser.add_argument("--dry-run", action="store_true", help="Run without writing output.csv or trace files.")
    args = parser.parse_args(argv)

    summary = run_pipeline(
        source=args.source,
        dataset_dir=args.dataset_dir,
        output_csv=args.output,
        traces_dir=args.traces_dir,
        case_id=args.case_id,
        offline=args.offline,
        inspect_media=not args.no_media,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
