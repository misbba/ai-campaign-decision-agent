"""CLI entry point for the independent campaign agent evaluator."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Literal

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import (
    DATASET_DIR,
    DEFAULT_OUTPUT_CSV,
    EVALUATION_DIR,
    TRACES_DIR,
)
from campaign_agent.evaluator import (
    DatasetEvaluationReport,
    evaluate_run,
    write_evaluation_markdown,
    write_usage_markdown,
)
from campaign_agent.gemini_client import ModelUsageRecord
from campaign_agent.tools.data_loader import DatasetRepository
from main import run_pipeline


def _collect_usage_from_traces(traces_dir: Path, case_ids: list[str]) -> list[ModelUsageRecord]:
    records: list[ModelUsageRecord] = []
    for cid in case_ids:
        tpath = traces_dir / f"{cid}.json"
        if not tpath.is_file():
            continue
        tdata = json.loads(tpath.read_text(encoding="utf-8"))
        for call in tdata.get("llm_calls", []):
            records.append(ModelUsageRecord(**call))
    return records


def run_evaluation(
    source: Literal["scored", "sample"] = "sample",
    dataset_dir: Path = DATASET_DIR,
    output_csv: Path | None = None,
    traces_dir: Path | None = None,
    eval_md_path: Path = EVALUATION_DIR / "evaluation.md",
    usage_md_path: Path = EVALUATION_DIR / "usage_report.md",
    generate_in_temp: bool = False,
    offline: bool = True,
    inspect_media: bool = False,
) -> DatasetEvaluationReport:
    """Run the evaluator (optionally executing an offline sample run in a temp dir first)."""
    if generate_in_temp:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_csv = tmp_dir / "eval_output.csv"
            tmp_traces = tmp_dir / "traces"
            run_pipeline(
                source=source,
                dataset_dir=dataset_dir,
                output_csv=tmp_csv,
                traces_dir=tmp_traces,
                offline=offline,
                inspect_media=inspect_media,
                dry_run=False,
            )
            return _evaluate_and_write(
                source=source,
                dataset_dir=dataset_dir,
                output_csv=tmp_csv,
                traces_dir=tmp_traces,
                eval_md_path=eval_md_path,
                usage_md_path=usage_md_path,
            )

    csv_target = output_csv or DEFAULT_OUTPUT_CSV
    traces_target = traces_dir or TRACES_DIR
    return _evaluate_and_write(
        source=source,
        dataset_dir=dataset_dir,
        output_csv=csv_target,
        traces_dir=traces_target,
        eval_md_path=eval_md_path,
        usage_md_path=usage_md_path,
    )


def _evaluate_and_write(
    source: Literal["scored", "sample"],
    dataset_dir: Path,
    output_csv: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_md_path: Path,
) -> DatasetEvaluationReport:
    with DatasetRepository(dataset_dir=dataset_dir) as repo:
        report = evaluate_run(
            repo=repo,
            output_csv=output_csv,
            traces_dir=traces_dir,
            source=source,
        )
        case_ids = [r.case_id for r in repo.load_requests(source)]

    usage_records = _collect_usage_from_traces(traces_dir, case_ids)
    write_evaluation_markdown(report, eval_md_path)
    write_usage_markdown(
        usage_records=usage_records,
        num_requests=report.total_expected_cases,
        run_label=f"{source} ({report.total_expected_cases} requests)",
        out_path=usage_md_path,
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate campaign agent outputs and write reports.")
    parser.add_argument("--source", choices=("scored", "sample"), default="sample")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--eval-md", type=Path, default=EVALUATION_DIR / "evaluation.md")
    parser.add_argument("--usage-md", type=Path, default=EVALUATION_DIR / "usage_report.md")
    parser.add_argument("--generate-temp", action="store_true", help="Run agent into temp dir before evaluating.")
    parser.add_argument("--offline", action="store_true", default=True)
    args = parser.parse_args(argv)

    report = run_evaluation(
        source=args.source,
        dataset_dir=args.dataset_dir,
        output_csv=args.output_csv,
        traces_dir=args.traces_dir,
        eval_md_path=args.eval_md,
        usage_md_path=args.usage_md,
        generate_in_temp=args.generate_temp,
        offline=args.offline,
    )
    print(
        json.dumps(
            {
                "source": report.source_name,
                "expected_cases": report.total_expected_cases,
                "passed": report.pass_count,
                "failed": report.fail_count,
                "overall_passed": report.overall_passed,
            },
            indent=2,
        )
    )
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
