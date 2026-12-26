# AI Campaign Decision Agent

A neuro-symbolic marketing budget allocation, A/B experimentation, and evidence-auditing agent built for the **HackerRank Orchestrate — December 2026** hackathon (**Challenge: *Are the Campaigns Working?***).

> **Note on Repository Contents:** In accordance with competition rules, original HackerRank datasets, private challenge test cases, generated submission outputs (`output.csv`, `code.zip`, `chat_transcript.zip`), API secrets, and per-case private evaluation traces are **excluded** from this public repository. All core application source code, tools, evaluation logic, and self-contained synthetic tests are included.

---

## Hackathon Details

- **Event:** HackerRank Orchestrate — December 2026
- **Challenge:** *Are the Campaigns Working?*
- **Target Scope:** Multi-campaign marketing budget optimization across 30 client campaigns and 500 decision requests under strict temporal cutoffs (`as_of`), secondary metric guardrails, and creative/experiment constraints.

---

## Problem Statement

On budget review day at a marketing agency, each client campaign has multiple ad variants (copy, static images, carousels, and videos), multiple target markets/channels (`case_scopes`), and historical delivery, funnel, and outcome reports arriving across different settlement dates. Each request specifies:

- A **remaining budget** (`budget_usd`) and **evidence cutoff date** (`as_of`).
- A **primary objective** (`cost_per_outcome`, `max_confirmed_outcomes`, or `net_value`).
- A **secondary guardrail metric** (e.g., return rate, uninstall rate, or verification rate with a `<=` or `>=` threshold).
- Additional operational rules such as **scope spend caps**, **per-ad spend/capacity limits**, **indivisible full-block reservations**, **A/B test comparisons**, **video segment engagement**, and **test cost/deadline feasibility**.

The agent must decide **which ads to fund, where to run them, and how much to allocate**, propose **controlled creative tests** when warranted, **leave unsupported spend unallocated**, and justify every claim with **grounded, cutoff-compliant citations**.

---

## Key Features

- **Strict Temporal Cutoff & Snapshot Resolution:** Enforces `delivery_date <= as_of`, `reported_on <= as_of`, and `effective_on <= as_of` across all 8 relational SQLite data sources, automatically selecting the latest authoritative snapshot while isolating upcoming scheduled limits.
- **Confirmed vs. Pending vs. Unavailable Handling:** Distinguishes measured zero (`0`) from pending settlement (`null`) and zero-denominator / missing reports (`unavailable`), preventing unverified placements from receiving budget.
- **Deterministic Financial & Guardrail Solver:** Computes `cost_per_outcome`, `max_confirmed_outcomes`, `net_value` (with per-ad contribution & incentive overrides), sensitivity checks, divisible cap-constrained allocations, and indivisible single-block reservations.
- **A/B Comparison & Test Feasibility Engine:** Pools multi-delivery A/B arms, flags multi-variable confounders and assignment caveats, and calculates exact two-arm media + setup costs and delivery + review result dates.
- **Creative Media & Video Inspection:** Uses **Pillow** for image metadata, multi-image carousel splitting, and normalized height-crop extraction, and **OpenCV (`opencv-python-headless`)** for extracting video keyframes aligned to `video_segment_metrics` timestamps.
- **Grounded Citations & Audit Traces:** Validates every `source_id` against the loaded `CaseBundle` via `EvidenceRegistry` so ungrounded or future-leaked citations are rejected, and writes structured per-case JSON traces.
- **Offline-Safe Optional Gemini Integration:** `GeminiClient` wraps the `google-genai` SDK lazily and falls back cleanly to **offline deterministic mode** (`--offline` or absent `GEMINI_API_KEY`) without failing or requiring API credentials.
- **Independent 14-Check Evaluator:** Independently audits CSV schema/encoding (UTF-8, LF), duplicate/missing `case_id`s, `as_of` cutoff leaks, superseded snapshot usage, KPI recalculation, A/B coverage, creative references, budget reconciliation, and guardrail compliance.

---

## Technology Stack

- **Language:** Python 3.13+
- **Validation & Data Modeling:** `pydantic` (`>=2.0.0`), `jsonschema` (`>=4.20.0`)
- **Storage & Tabular Data:** `sqlite3` (standard library, opened read-only via `?mode=ro`), `csv`, `json`
- **Media & Video Processing:** `pillow` (`>=11.0.0`), `opencv-python-headless` (`>=4.10.0`)
- **LLM SDK (Optional):** `google-genai` (`>=1.0.0`), `python-dotenv` (`>=1.0.0`)
- **Testing:** `pytest` (`>=8.0.0`)

---

## Architecture & Workflow

```text
Marketing Request + as_of Cutoff
        │
        ▼
[1. Data Loader (data_loader.py)] ──► Read-only SQLite + Briefs + Media Paths (enforces <= as_of)
        │
        ├──► [2. Brief & Scope Tools] ──► Eligible bookable scopes vs. $0-cap / ineligible / peer scopes
        ├──► [3. Performance & KPI Tools] ──► Delivery pooling + primary/secondary KPIs & statuses
        ├──► [4. A/B Test Tool] ──► Arm pooling, confounders, 2-arm test cost & deadline feasibility
        ├──► [5. Media Tool (Pillow/OpenCV)] ──► Carousel parsing, crop previews, video keyframes
        │
        ▼
[6. Deterministic Allocator & Validator (allocator_tool.py)]
        │   • Enforces budget_usd, scope caps, active ad_limits, remaining_capacity, indivisible blocks
        │   • Leaves unsupported budget in unallocated_budget_usd
        ▼
[7. Orchestrator (agent.py) + Optional GeminiClient]
        │   • Builds grounded Creative Recommendations, Comparisons, Evidence Refs & Rationale
        ▼
[8. Outputs & Independent Evaluator (evaluator.py)]
            • Generates UTF-8 LF output.csv + per-case JSON traces
            • Audits Schema, Evidence, Reasoning, and Decision invariants
```

---

## Project Structure

```text
ai-campaign-decision-agent/
├── README.md                          # Project documentation
├── .gitignore                         # Excludes datasets, secrets, caches, traces, and ZIPs
├── .env.example                       # Optional Gemini API configuration template (no secrets)
├── requirements.txt                   # Python package dependencies
├── pytest.ini                         # Pytest configuration
├── main.py                            # CLI runner for the campaign planning agent
├── assets/
│   └── README.md                      # Instructions for adding your HackerRank certificate image
├── campaign_agent/
│   ├── __init__.py
│   ├── config.py                      # Path resolution & optional .env / Gemini settings
│   ├── gemini_client.py               # Offline-safe Google Gemini API wrapper & token tracker
│   ├── agent.py                       # CampaignPlannerAgent orchestrator & CSV/trace formatter
│   ├── evaluator.py                   # Independent 14-check Schema/Evidence/Reasoning/Decision auditor
│   └── tools/
│       ├── __init__.py
│       ├── data_loader.py             # Read-only CSV, brief, media, and SQLite loader with as_of cutoffs
│       ├── brief_tool.py              # Campaign brief extraction
│       ├── scope_tool.py              # Scope eligibility & spend-cap classification
│       ├── performance_tool.py        # Delivery, outcome, video segment & peer aggregation
│       ├── kpi_tool.py                # Primary & secondary KPI math & sensitivity helpers
│       ├── ab_test_tool.py            # A/B comparison analysis & test feasibility calculator
│       ├── media_tool.py              # Pillow image/crop & OpenCV video frame inspection
│       ├── allocator_tool.py          # Constraint parser, allocation solver & plan validator
│       └── trace_tool.py              # Grounded EvidenceRegistry & per-case trace builder
├── evaluation/
│   └── main.py                        # CLI entry point for running the independent evaluator
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── synthetic_fixtures.py          # Self-contained synthetic SQLite, brief, image & video generator
    └── test_standalone_suite.py       # Standalone unit, integration & adversarial tests
```

---

## Installation & Execution

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/misbba/ai-campaign-decision-agent.git
cd ai-campaign-decision-agent

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Optional Environment Configuration

If you have a Google Gemini API key and want to enable optional qualitative rationale synthesis:

```bash
cp .env.example .env
# Add your GEMINI_API_KEY inside .env (never commit .env)
```

Without `.env` or `GEMINI_API_KEY`, the agent automatically executes in **offline deterministic mode**.

### 3. Run the Standalone Test Suite

The included tests build temporary synthetic SQLite databases, briefs, `.jpg` images, and `.mp4` videos on the fly so they run without external challenge data:

```bash
pytest -v
```

### 4. Run Against a Compatible Dataset Directory

If you supply a dataset matching the expected schema (either at `./dataset` or via `--dataset-dir` / `ORCHESTRATE_DATASET_DIR`):

```bash
# Generate campaign decisions and traces in offline deterministic mode
python main.py --source scored --dataset-dir /path/to/dataset --output ./output.csv --offline

# Run the independent evaluator on the generated output and traces
python evaluation/main.py --source scored --dataset-dir /path/to/dataset --output-csv ./output.csv
```

---

## Testing & Evaluation Results

- **Standalone Synthetic Test Suite (`tests/test_standalone_suite.py`):** Verifies read-only SQLite access, `as_of` cutoff enforcement, superseded snapshot resolution, carousel path splitting, KPI & guardrail math, Pillow image cropping, OpenCV video frame extraction, A/B arm pooling & test feasibility, indivisible block allocation, `EvidenceRegistry` grounding, CLI UTF-8/LF CSV output, and adversarial evaluator checks (future-leak detection, CRLF rejection, and usage cost calculation).
- **Hackathon Benchmark Results (recorded in offline deterministic mode on the original challenge run):**
  - **Development / Sample Calibration:** `37 / 37` sample cases matched expected allocations, unallocated budgets, and KPI metrics, and passed `37 / 37` evaluator checks.
  - **Full Scored Run:** `500 / 500` scored cases processed and passed all independent evaluator checks (`0` missing, `0` duplicate, `0` schema errors, `0` live model calls, `$0.000000` API cost).
  - *Note: Private challenge datasets, `output.csv`, and per-case evaluation artifacts are intentionally excluded from this repository.*

---

## Honest Implementation Limitations

Because the hackathon solution ran in **offline deterministic mode** without a configured `GEMINI_API_KEY`:

1. **No Semantic Image or Video Understanding:** `campaign_agent/tools/media_tool.py` inspects deterministic file metadata, pixel dimensions, color statistics, Pillow crop geometry, and OpenCV video keyframes aligned to `video_segment_metrics` timestamps. It **does not** perform semantic vision understanding (such as visually confirming whether a partial crop hides an out-of-market storefront address or identifying visual subjects inside video frames or peer creatives).
2. **No Live Multimodal Gemini Reasoning:** Although `campaign_agent/gemini_client.py` and the optional synthesis hook in `campaign_agent/agent.py` are implemented and tested offline, no live Gemini API calls were executed during the benchmark run. Creative recommendations, proposed test designs, and rationales were generated deterministically from structured database fields, `video_segment_metrics`, `ad_limits`, `ab_tests`, and request templates.
3. **Unparsed Qualitative Nuances:** Complex natural-language placement criteria or visual nuances not captured by the deterministic constraint parsers in `allocator_tool.py` are not semantically interpreted in offline mode.

---

## Hackathon Certificate

The [`assets/`](./assets/README.md) directory is prepared for your official **HackerRank Orchestrate — December 2026** certificate image.

- **Where to place it:** Save your certificate image inside [`assets/`](./assets/README.md) (for example, `assets/certificate.png`).
- Once added, replace this note with an image embed pointing to `./assets/certificate.png`.
