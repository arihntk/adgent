# Are the Campaigns Working? — Campaign Budget Agent & Evaluator

Solution for **HackerRank Orchestrate — December 2026** across 30 client campaigns, 500 scored marketing requests (`dataset/marketing_requests.csv`), 37 worked sample cases (`dataset/sample_marketing_requests.csv`), 8 SQLite databases, and 88 local image/video creative assets (`dataset/media/`).

---

## System Architecture

```mermaid
flowchart TD
    subgraph Data["Dataset Layer (Read-Only)"]
        MR["marketing_requests.csv / sample_marketing_requests.csv"]
        SQL["8 SQLite DBs (ads, case_scopes, ad_limits, delivery_report, outcome_reports, secondary_reports, ab_tests, video_segment_metrics)"]
        BR["30 Campaign Briefs (dataset/campaign_briefs/*.md)"]
        MD["88 Media Assets (JPG images & MP4 videos)"]
    end

    subgraph Retrieval["Evidence & Multimodal Inspection"]
        ET["EvidenceTools (code/agent/tools.py) - as_of cutoff, snapshot selection, peer lookup, metric math"]
        CI["CreativeInspector (code/agent/creative_inspector.py) - ffmpeg keyframes + Gemini Vision cache"]
    end

    subgraph Agent["Planning & Self-Verification Loop"]
        PL["CampaignPlannerAgent (code/agent/planner.py) - Gemini tool-calling & structured plan JSON"]
        FT["On-Demand Tools: inspect_focused_media (crops/windows) & lookup_delivery"]
        VR["Deterministic Verifier (code/agent/verifier.py) - schema, budget sum, caps, limits, citations"]
    end

    subgraph Outputs["Generated Artifacts & Whole-Agent Evaluation"]
        OUT["output.csv (repo root) + code/traces/*.json"]
        EV["Whole-Agent Evaluator (code/evaluation/main.py) - deterministic audit + Gemini LLM judge"]
        RPT["evaluation/evaluation.md & evaluation/usage_report.md"]
    end

    MR --> ET
    SQL --> ET
    BR --> ET
    MD --> CI
    ET --> PL
    CI --> PL
    PL <--> FT
    PL --> VR
    VR -- "Invariant violation (up to 2 repairs)" --> PL
    VR -- "Valid plan" --> OUT
    OUT --> EV
    ET --> EV
    EV --> RPT
```

---

## Repository & Module Layout

| Path | Responsibility |
| --- | --- |
| `code/main.py` | CLI entry point: pre-warms creative inspection cache, runs `CampaignPlannerAgent` across requests in parallel, serializes compact single-line JSON to `output.csv`, and writes `code/evaluation/usage_report.md`. |
| `code/agent/db.py` | `DatasetRepository`: thread-safe, read-only SQLite connector for all 8 `.sqlite` files, campaign briefs, and request CSVs. |
| `code/agent/tools.py` | `EvidenceTools`: assembles each case's `as_of`-filtered evidence dossier, distinguishes signed reconciliations from operational dashboard snapshots, computes primary (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary (`<=` / `>=`) metrics, and resolves peer/referenced `delivery_XXXX` records. |
| `code/agent/creative_inspector.py` | `CreativeInspector`: extracts representative video keyframes via `ffmpeg`/`ffprobe` and encodes images via Pillow; runs Gemini Vision once per unique `media_path` into `code/cache/creative_inspections.json` and exposes `inspect_focused_media` for targeted image crops (e.g., top 76%) or video timestamp windows. |
| `code/agent/gemini_client.py` | `GeminiClient`: thread-safe Google Gemini REST API client (`generateContent`) with `.env` loading, exponential backoff retries, tool-calling support, and exact token accounting (prompt, candidate, and thought tokens). |
| `code/agent/planner.py` | `CampaignPlannerAgent`: orchestrates tool calls (`inspect_focused_media`, `lookup_delivery`), synthesizes the 7-column plan matching `dataset/output_json.md`, runs the repair loop on verifier failures, and writes full per-case traces to `code/traces/<case_id>.json`. |
| `code/agent/verifier.py` | `verify_plan`: deterministic guardrail checking output JSON schema, budget conservation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`), scope eligibility (`eligible == 1`), scope caps, active `ad_limits`, secondary limit compliance on funded placements, and `source_id` citation validity. |
| `code/agent/usage_tracker.py` | `UsageTracker`: thread-safe accumulator tracking model calls, input/output tokens, and estimated USD costs per model and pipeline stage. |
| `code/evaluation/main.py` | Whole-agent evaluator auditing every case across **Evidence**, **Reasoning**, and **Decision**, plus `--compare-sample` benchmarking against `dataset/sample_output.csv`. Writes `code/evaluation/evaluation.md` and updates `code/evaluation/usage_report.md`. |
| `code/tests/` | Unit tests (`test_tools.py`, `test_verifier.py`, `test_evaluator.py`) covering cutoff enforcement, snapshot selection, peer resolution, invariant checks, and evaluator logic. |

---

## Methodology

### 1. Evidence Retrieval & Cutoff Rules (`as_of`)
- Every SQLite query filters `delivery_date <= as_of` and `reported_on <= as_of`. Post-cutoff records are withheld from the agent and counted for auditability.
- **Snapshot precedence**: When multiple `outcome_reports` snapshots exist for the same `(delivery_id, event)` by `as_of`, signed reconciliations/reviews are selected as the active outcome count over operational dashboard exports (while keeping all visible snapshots in the dossier so funnel/dashboard discrepancies can be explained).
- **Pending vs. settled**: Secondary metrics with `numerator IS NULL` at `as_of` are marked `pending` (`meets_limit: null`) and blocked from live rollout funding unless the request explicitly specifies fixed projected-booking terms.
- **Peer & referenced deliveries**: When a request cites a peer brand or external `delivery_XXXX` (often linked to `case_id = NULL` peer scopes), `EvidenceTools` resolves its delivery, scope, outcome/secondary reports, ad copy, and cached creative inspection.

### 2. Multimodal Creative Inspection
- All 88 unique local assets (60 `.jpg`, 28 `.mp4`) are inspected once via `CreativeInspector` to capture opening scenes, verbatim on-screen text overlays and vertical placement, product models/counts, addresses/storefronts, and video scene timelines.
- During planning, the agent can call `inspect_focused_media(ad_id, question, top_pct, start_sec, end_sec)` to crop images (e.g., verifying whether an address disappears in a top-76% crop) or zoom into specific video playback windows.

### 3. How A/B Comparisons & Proposed Tests Are Used
- **Completed tests (`status: "analyzed"`)**: Retrieved from `ab_tests.sqlite` (where `reported_on <= as_of`). The agent checks `changed_element` and `held_fixed` to distinguish single-element causal isolation from multi-variable confounding, reports both arms' primary and secondary metrics, and states whether the winner clears the secondary limit.
- **Proposed tests (`status: "proposed"`)**: When a request asks for a follow-up experiment, the agent isolates one creative/copy/opening variable, holds audience/placement/offer/CTA fixed, states the `decision_rule`, and—when test pricing, audience capacity, or target dates are supplied—computes `estimated_cost_usd`, `available_for_test_usd` (remaining rollout unallocated budget), `fits_budget`, and `fits_deadline` (delivery days + reporting window).

### 4. How the Evaluator Reviews Decisions
`code/evaluation/main.py` evaluates each case from trace to final CSV across three pillars:
1. **Evidence**: Confirms the trace retrieved the matching `campaign_brief`, all `case_scopes`, enforced `as_of` cutoffs, and cited only valid `source_id`s from the dossier.
2. **Reasoning**: Deterministically cross-checks reported `decision_metrics_json` values against dossier calculations, verifies completed `ab_tests` are analyzed, validates proposed test cost/budget math, and runs a Gemini LLM judge to verify creative claims, visual/timestamp citations, and rationale alignment.
3. **Decision**: Re-runs `verify_plan` to confirm budget conservation, scope eligibility, scope/ad caps, and secondary metric limit compliance (`PASS` / `WARN` / `FAIL` per `case_id` in `code/evaluation/evaluation.md`).

---

## Setup

### Prerequisites
- Python 3.9+
- `ffmpeg` and `ffprobe` installed on `PATH` (for video keyframe extraction)
- A Google Gemini API key

### Install Dependencies & Configure Environment
```bash
pip install -r code/requirements.txt
cp code/.env.example .env
```
Edit `.env` at the repository root and set your key:
```ini
GEMINI_API_KEY=your_actual_key_here
GEMINI_PLANNER_MODEL=gemini-2.5-flash
GEMINI_CREATIVE_MODEL=gemini-2.5-flash
GEMINI_EVAL_MODEL=gemini-2.5-flash
```
> Keep `.env` out of version control and out of `code.zip`.

---

## Commands to Reproduce

Run all commands from the repository root.

### 1. Run Unit Tests (Offline)
```bash
python3 -m unittest discover -s code/tests -v
```

### 2. Validate on the 37 Sample Requests
```bash
python3 code/main.py \
  --input dataset/sample_marketing_requests.csv \
  --output /tmp/sample_output_pred.csv \
  --traces-dir /tmp/sample_traces \
  --usage-dir /tmp/sample_usage

python3 code/evaluation/main.py \
  --input dataset/sample_marketing_requests.csv \
  --output /tmp/sample_output_pred.csv \
  --traces-dir /tmp/sample_traces \
  --eval-md /tmp/sample_eval.md \
  --usage-dir /tmp/sample_usage \
  --compare-sample dataset/sample_output.csv
```

### 3. Generate Full Scored `output.csv` and Evaluation Reports
```bash
python3 code/main.py
python3 code/evaluation/main.py
```
This produces:
- `output.csv` at the repository root (500 rows matching `dataset/marketing_requests.csv`)
- `code/traces/<case_id>.json` (per-case agent traces)
- `code/evaluation/evaluation.md` (per-case verdicts across all 500 cases)
- `code/evaluation/usage_report.md` (combined token usage and estimated USD cost report)

---

## Reproducibility, Costs & Nondeterminism

- **Temperature & Caching**: `CreativeInspector` and verifier repairs run at `temperature=0.0`; `CampaignPlannerAgent` runs at `temperature=0.1`. Pre-warming `code/cache/creative_inspections.json` ensures every unique media asset is analyzed once and reused deterministically across all 500 cases.
- **Nondeterminism**: Minor phrasing differences may still occur in `rationale`, `detail`, and free-text descriptions across fresh API runs, and on-demand `inspect_focused_media` calls can vary slightly if invoked on borderline visual crops.
- **Token & Cost Accounting**: Exact call counts, input/output/thought tokens, per-model breakdowns, and per-request averages for the scored run are logged by `UsageTracker` into `code/evaluation/usage_report.md`.
