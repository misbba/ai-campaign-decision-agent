# 📊 AI Campaign Decision Agent

**Deterministic, evidence-grounded marketing budget allocation, A/B comparison, and independent evaluation engine.**

[![Python](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Hackathon](https://img.shields.io/badge/HackerRank_Orchestrate-Dec_2026_%7C_Rank_2761-00EA64?logo=hackerrank&logoColor=white)](https://github.com/misbba/ai-campaign-decision-agent)
[![Execution Mode](https://img.shields.io/badge/Mode-Offline_Deterministic-4B5563)](#evaluation)

> **Public Repository Scope:** In compliance with competition rules, original challenge datasets, private test cases, generated submission outputs (`output.csv`, archives), API secrets, and per-case evaluation traces are excluded from this repository. All reusable agent modules, tools, evaluator logic, configuration templates, and self-contained synthetic tests are included.

---

## 📌 Project Overview

**AI Campaign Decision Agent** is a modular Python decision-making and verification system built for multi-campaign marketing budget optimization. Given a decision request, an evidence cutoff date (`as_of`), relational campaign performance tables, markdown briefs, and creative assets, the agent determines:

- **Which ad variants to fund** and **in which eligible markets/channels (`case_scopes`)**.
- **How much budget to allocate** under scope caps, ad-level spend/capacity limits, and indivisible full-block constraints.
- **How much unsupported budget to leave unallocated** (`unallocated_budget_usd`).
- **What A/B test findings or follow-up creative experiments** are supported by historical data and video segment engagement.

Every numerical decision, guardrail check, and allocation is computed deterministically in Python and validated against an independent 14-check evaluator (`campaign_agent/evaluator.py`) with strict `source_id` grounding.

---

## 🏆 Hackathon Achievement

| Detail | Information |
| --- | --- |
| **Event** | HackerRank Orchestrate — December 2026 |
| **Challenge** | *Are the Campaigns Working?* |
| **Result** | **Rank 2316** |
| **Repository** | [github.com/misbba/ai-campaign-decision-agent](https://github.com/misbba/ai-campaign-decision-agent) |

The solution was developed and executed in **offline deterministic mode** (`0` live LLM API calls), pairing strict temporal SQLite resolution and deterministic constraint optimization with an independent verification suite.

---

## 🎯 Problem Statement

On budget review day at a marketing agency, each client campaign runs multiple ad creatives (text, images, multi-slide carousels, and videos) across different audiences, platforms, and regions. Performance reports, secondary quality audits, and operational spend clearances settle at different dates.

For each request, the system must:

1. Optimize a specified **primary objective** (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`).
2. Protect a **secondary guardrail metric** (`<=` or `>=` threshold on rates such as return, uninstall, cancellation, or verification rate).
3. Respect the **`as_of` evidence cutoff**—excluding future reports (`reported_on > as_of`, `delivery_date > as_of`) and resolving superseded snapshots.
4. Distinguish **confirmed** metrics (including measured `0`) from **pending** (`null`) and **unavailable** metrics.
5. Enforce **scope eligibility**, **scope caps**, **active `ad_limits`** (including `remaining_capacity` and indivisible block prices), and **test cost/deadline feasibility** when proposing A/B experiments.
6. Emit compact, UTF-8 LF CSV records with grounded citations (`evidence_refs_json`) and auditable JSON execution traces.

---

## ✨ Key Features

- **Cutoff-Enforced Read-Only Data Layer (`data_loader.py`):** Opens all 8 SQLite databases via `?mode=ro` URIs, splits newline-delimited carousel paths in `ads.media_path`, enforces `<= as_of` cutoffs across every table, resolves superseded report snapshots, and separates active vs. upcoming `ad_limits`.
- **Scope & Placement Filtering (`scope_tool.py`):** Separates bookable scopes (`eligible=1`, `max_spend_usd > 0`) from ineligible (`eligible=0`), `$0`-cap, and external peer/reference scopes.
- **Multi-Delivery Aggregation & KPI Engine (`performance_tool.py`, `kpi_tool.py`):** Pools multi-delivery `(scope_id, ad_id)` records, computes `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (with per-ad contribution and incentive adjustments), and exposes sensitivity helpers (`simulate_secondary_delta`, `max_tolerable_numerator`, `project_block_outcomes`).
- **A/B Comparison & Test Feasibility (`ab_test_tool.py`):** Pools multi-delivery A/B arms, flags pooling caveats in `assignment_method` and multi-variable confounders in `changed_element`, and computes 2-arm test cost, budget shortfall, and delivery + review result dates (`evaluate_test_feasibility`).
- **Deterministic Media & Video Frame Inspection (`media_tool.py`):** Extracts image dimensions, color statistics, and normalized height crops via **Pillow**, and extracts video metadata and keyframes aligned to `video_segment_metrics` timestamps via **OpenCV**.
- **Constraint Parser & Budget Allocator (`allocator_tool.py`):** Parses structured rules from `question` and `ad_limits.reason` (indivisible blocks, per-ad contributions, crop ratios, test floors, setup fees, daily capacities) and solves both divisible and indivisible single-block allocations with post-allocation validation.
- **Citation Grounding & Audit Traces (`trace_tool.py`):** `EvidenceRegistry` rejects any `source_id` absent from the loaded `CaseBundle`, and `save_trace` writes per-case JSON traces.
- **Offline-Safe Optional Gemini Interface (`gemini_client.py`):** Lazily loads `GEMINI_API_KEY` from `.env` and automatically runs in `offline_deterministic` mode when no key is configured or `--offline` is passed.
- **Independent 14-Check Evaluator (`evaluator.py`):** Audits output CSV schema/encoding, duplicate/missing `case_id`s, `as_of` cutoff leaks, superseded snapshot citations, independent KPI recomputation, A/B coverage, creative references, budget reconciliation, and guardrail compliance.

---

## 🏗️ System Architecture

The codebase follows a modular **neuro-symbolic architecture** where deterministic Python tools handle all data loading, temporal filtering, arithmetic, media extraction, constraint solving, and validation, while `GeminiClient` provides an optional, offline-safe synthesis hook:

```mermaid
flowchart TD
    Req["Marketing Request CSV + as_of Cutoff"] --> DL["data_loader.py\nRead-Only SQLite, Briefs & Media"]
    DL --> Brief["brief_tool.py\nBrief Context"]
    DL --> Scope["scope_tool.py\nEligibility & Caps"]
    DL --> Perf["performance_tool.py\nDelivery & Peer Aggregation"]
    DL --> Media["media_tool.py\nPillow Crops & OpenCV Frames"]
    Perf --> KPI["kpi_tool.py\nPrimary & Secondary KPIs"]
    Perf --> AB["ab_test_tool.py\nA/B Pooling & Feasibility"]
    Scope --> Alloc["allocator_tool.py\nConstraint Solver & Validator"]
    KPI --> Alloc
    AB --> Agent["agent.py\nCampaignPlannerAgent"]
    Media --> Agent
    Brief --> Agent
    Alloc --> Agent
    Gemini["gemini_client.py\nOptional Gemini Hook (Offline-Safe)"] -.-> Agent
    Agent --> Trace["trace_tool.py\nEvidenceRegistry & JSON Traces"]
    Agent --> Out["output.csv (UTF-8, LF)"]
    Out --> Eval["evaluator.py\n14-Check Independent Auditor"]
    Trace --> Eval
```

---

## 🛠️ Technology Stack

| Layer | Technologies Used |
| --- | --- |
| **Core Language** | Python 3.13+ |
| **Data & Validation** | `pydantic` (`>=2.0.0`), `jsonschema` (`>=4.20.0`), `sqlite3` (read-only `?mode=ro`), `csv`, `json` |
| **Media & Video Processing** | `pillow` (`>=11.0.0`), `opencv-python-headless` (`>=4.10.0`) |
| **LLM SDK (Optional)** | `google-genai` (`>=1.0.0`), `python-dotenv` (`>=1.0.0`) |
| **Testing** | `pytest` (`>=8.0.0`) |

---

## ⚙️ Project Workflow

For each request row, `main.py` and `CampaignPlannerAgent.plan_case` execute the following pipeline:

1. **Load Cutoff-Filtered Bundle:** `DatasetRepository.load_case_bundle` reads the campaign brief, case scopes, deliveries (`delivery_date <= as_of`), peer/referenced deliveries, latest outcome/secondary snapshots (`reported_on <= as_of`), active/upcoming `ad_limits` (`effective_on <= as_of`), `ab_tests`, and `video_segment_metrics`.
2. **Evaluate Brief & Scopes:** Extracts campaign goals/deadlines (`retrieve_brief`) and filters out ineligible (`eligible=0`) or `$0`-cap scopes (`evaluate_scopes`).
3. **Aggregate Performance & Parse Constraints:** Summarizes deliveries (`analyze_historical_performance`) and extracts structured rules from `question` and `ad_limits.reason` (`parse_question_constraints`, `parse_ad_limit_rules`).
4. **Compute KPIs & Guardrails:** Calculates `cost_per_outcome`, `max_confirmed_outcomes`, or `net_value` alongside `confirmed`, `pending`, or `unavailable` secondary limit checks (`compute_placement_kpis`).
5. **Analyze A/B Tests & Inspect Media:** Pools completed A/B arms (`analyze_ab_tests`) and runs cached Pillow/OpenCV inspection (`inspect_ad_media`) for image crops and video segment frames.
6. **Optimize & Validate Allocations:** Allocates budget across eligible guardrail-passing placements (or selects at most one indivisible block), keeps unsupported spend in `unallocated_budget_usd`, and verifies all constraints (`validate_and_allocate`).
7. **Synthesize Output & Grounded Trace:** Builds creative/test proposals (`evaluate_test_feasibility`), generates a deterministic rationale (with optional `GeminiClient` polish when a key is configured), validates all `source_id` citations via `EvidenceRegistry`, writes `output.csv` (UTF-8, LF), and saves per-case JSON traces.
8. **Independent Evaluation:** `evaluation/main.py` audits the generated CSV and traces across Evidence, Reasoning, and Decision checks and writes `evaluation.md` and `usage_report.md`.

---

## 📁 Project Folder Structure

```text
ai-campaign-decision-agent/
├── .env.example                       # Optional Gemini API template (no secrets)
├── .gitignore                         # Ignores datasets, .env, .venv, caches, traces & ZIPs
├── main.py                            # CLI runner for CampaignPlannerAgent
├── pytest.ini                         # Pytest configuration
├── README.md                          # Project documentation
├── requirements.txt                   # Minimal Python dependencies
├── campaign_agent/
│   ├── __init__.py
│   ├── config.py                      # Path resolution, ORCHESTRATE_DATASET_DIR & .env loader
│   ├── gemini_client.py               # Offline-safe Google Gemini API wrapper & token tracker
│   ├── agent.py                       # CampaignPlannerAgent orchestrator & CSV/trace formatter
│   ├── evaluator.py                   # Independent Schema/Evidence/Reasoning/Decision auditor
│   └── tools/
│       ├── __init__.py
│       ├── data_loader.py             # Read-only CSV, brief, media & SQLite loader
│       ├── brief_tool.py              # Campaign brief extraction
│       ├── scope_tool.py              # Scope eligibility & spend-cap classification
│       ├── performance_tool.py        # Delivery, funnel, outcome & peer aggregation
│       ├── kpi_tool.py                # Primary/secondary KPI math & sensitivity helpers
│       ├── ab_test_tool.py            # Completed A/B arm pooling & 2-arm test feasibility
│       ├── media_tool.py              # Pillow image/crop & OpenCV video frame extraction
│       ├── allocator_tool.py          # Constraint parser, solver & deterministic validator
│       └── trace_tool.py              # Grounded EvidenceRegistry & JSON trace writer
├── evaluation/
│   └── main.py                        # CLI entry point for the independent evaluator
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── synthetic_fixtures.py          # Self-contained synthetic SQLite, brief, image & video builder
    └── test_standalone_suite.py       # Standalone unit, integration & adversarial tests
```

---

## 🚀 Installation and Setup

1. **Clone the repository:**

```bash
git clone https://github.com/misbba/ai-campaign-decision-agent.git
cd ai-campaign-decision-agent
```

2. **Create and activate a local virtual environment:**

```bash
python -m venv .venv
```

- **Linux / macOS:**

```bash
source .venv/bin/activate
```

- **Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

---

## 🔐 Environment Configuration

Copy [`.env.example`](.env.example) to `.env` only if you want to configure optional Gemini API settings:

```bash
cp .env.example .env
```

Available variables in `.env.example`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(empty)* | Optional Google Gemini API key (`GOOGLE_API_KEY` also checked as fallback) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Default text reasoning model when live Gemini mode is enabled |
| `GEMINI_MEDIA_MODEL` | `gemini-2.5-flash` | Default multimodal model reference |
| `ORCHESTRATE_DATASET_DIR` | `./dataset` | Optional override for dataset directory path (read in `config.py`) |

- **Security:** Never commit `.env` or real API credentials. `.gitignore` excludes `.env`, `.env.*`, `*.pem`, and `*.key`.
- **Offline fallback:** If `GEMINI_API_KEY` is empty or omitted, `GeminiClient.is_available` returns `False` and the agent automatically runs in `offline_deterministic` mode without making external API calls.

---

## ▶️ How to Run the Project

Provide a compatible dataset directory (with the 8 SQLite files, `campaign_briefs/`, `media/`, and request CSVs) via `--dataset-dir` or `ORCHESTRATE_DATASET_DIR`:

```bash
# Run all scored requests in offline deterministic mode
python main.py --source scored --dataset-dir /path/to/dataset --output ./output.csv --offline
```

Useful CLI flags in [`main.py`](main.py):

- `--source {scored,sample}` — select `marketing_requests.csv` or `sample_marketing_requests.csv`
- `--case-id <id>` — run a single request
- `--traces-dir <dir>` — customize output directory for per-case JSON traces (default: `evaluation/traces`)
- `--offline` — force `offline_deterministic` mode
- `--no-media` — skip OpenCV/Pillow media inspection
- `--dry-run` — run without writing `output.csv` or trace files

---

## 🧪 How to Run Tests

The test suite in [`tests/test_standalone_suite.py`](tests/test_standalone_suite.py) generates temporary synthetic SQLite databases, markdown briefs, JPEG images, and MP4 videos via [`tests/synthetic_fixtures.py`](tests/synthetic_fixtures.py), requiring no external dataset or API key:

```bash
pytest -v
```

The standalone suite covers:
- Read-only SQLite enforcement, `as_of` cutoffs, superseded snapshot resolution, and carousel path splitting
- Brief retrieval, scope eligibility, multi-delivery aggregation, and KPI/sensitivity/block-projection math
- A/B arm pooling, test feasibility math, Pillow height cropping, and OpenCV video frame extraction
- Divisible and indivisible block allocation, `EvidenceRegistry` grounding, and offline `GeminiClient` safety
- End-to-end `main.py` and `evaluation/main.py` CLI execution plus adversarial schema/future-leak detection

---

## ✅ Evaluation

Run the independent evaluator via [`evaluation/main.py`](evaluation/main.py):

```bash
python evaluation/main.py --source scored --dataset-dir /path/to/dataset --output-csv ./output.csv --traces-dir ./evaluation/traces
```

Optional flags: `--eval-md <path>`, `--usage-md <path>`, and `--generate-temp` (runs the agent into a temporary directory before evaluating).

### What the Evaluator Audits

| Dimension | Verified Checks |
| --- | --- |
| **Schema & Coverage** | UTF-8 encoding, LF line endings (rejects CRLF), exact header, compact single-line JSON arrays, unique/complete `case_id` coverage |
| **Evidence** | Brief retrieval accuracy, `as_of` cutoff compliance, superseded snapshot rejection, valid video segment ranges, `source_id` grounding |
| **Reasoning** | Independent recalculation of `cost_per_outcome`, `max_confirmed_outcomes`, `net_value`, and secondary rates; `confirmed` / `pending` / `unavailable` status checks; A/B comparison & test-budget consistency |
| **Decision** | Budget reconciliation (`alloc + unallocated == budget`), scope eligibility & caps, active `ad_limits` (`max_spend_usd`, `remaining_capacity`), indivisible block rules, and guardrail compliance |

### Final Execution Mode & Reported Benchmark

- **Execution Mode:** `offline_deterministic` (`0` live Gemini API calls, `0` input/output tokens, `$0.000000` API cost).
- **Hackathon Run Results (on the private challenge dataset, excluded from this repo):**
  - **Sample calibration:** `37 / 37` cases passed independent evaluation.
  - **Scored benchmark:** `500 / 500` cases processed and passed the independent evaluator (`0` schema errors, `0` missing/duplicate IDs).

---

## ⚠️ Limitations and Future Improvements

### Current Limitations (Offline Deterministic Mode)
- **No Semantic Image or Video Understanding:** `media_tool.py` inspects deterministic metadata, RGB stats, Pillow crop geometry, and OpenCV keyframes aligned to `video_segment_metrics` timestamps. It does **not** semantically interpret visual content inside images or video frames.
- **No Live Gemini Reasoning Used in Final Run:** Although `GeminiClient` and the optional `_synthesize_rationale_with_gemini` hook are implemented and unit-tested, the hackathon submission ran strictly offline with `0` live model calls; recommendations and rationales were built deterministically from structured database records and request rules.
- **Rule-Based Text Parsing Scope:** Nuanced natural-language placement instructions outside the deterministic regex/rule parsers in `allocator_tool.py` are not semantically interpreted in offline mode.

### Future Improvements
- Enable cached multimodal VLM creative tagging via `GeminiClient.generate_json(image_parts=...)` to inspect cropped image regions and extracted video keyframes semantically.
- Add structured tool-calling loops with deterministic verification guardrails for open-ended creative brief generation.
- Expand deterministic parsers for complex multi-condition audit rules and add CI workflow automation for `pytest`.

---

## 👤 Author

- **GitHub:** [@misbba](https://github.com/misbba)
- **Project:** [ai-campaign-decision-agent](https://github.com/misbba/ai-campaign-decision-agent)
