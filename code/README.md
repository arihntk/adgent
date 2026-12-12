# Campaign Planning Agent & Evaluator

Solution for **HackerRank Orchestrate — December 2026 ("Are the Campaigns Working?")**.

## Architecture

1. **Evidence & Cutoff Retrieval (`code/agent/tools.py`, `code/agent/db.py`)**
   - Queries the 8 read-only SQLite databases (`ads`, `case_scopes`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) and `dataset/campaign_briefs/*.md`.
   - Enforces the `as_of` cutoff (`delivery_date <= as_of`, `reported_on <= as_of`), distinguishes signed reconciliations from operational dashboard exports, resolves peer and referenced `delivery_XXXX` extracts, and computes exact primary (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary (`<=` / `>=`) metrics.
2. **Multimodal Creative Inspector (`code/agent/creative_inspector.py`)**
   - Uses `ffmpeg`/`ffprobe` to extract timestamped video keyframes and Pillow to prepare images, then inspects all unique media assets with Gemini Vision (`gemini-2.5-flash`) to extract visible copy, product models, storefront addresses, crop-sensitive elements, and scene timelines.
   - Caches per-media visual analyses in `code/cache/creative_inspections.json` (eliminating duplicate VLM calls across 500 cases) while exposing `inspect_focused_media` as a live on-demand tool for image crops (e.g., top 76%) or specific video playback windows.
3. **Campaign Planner & Deterministic Verifier (`code/agent/planner.py`, `code/agent/verifier.py`)**
   - Synthesizes structured campaign plans matching `dataset/output_json.md`.
   - Runs a deterministic invariant verifier checking JSON schema, budget conservation (`sum(allocation_usd) + unallocated_budget_usd == budget_usd`), scope eligibility & caps, effective ad limits, secondary limit compliance, and `source_id` validity, triggering an automated repair loop on any violation.
   - Logs per-case traces to `code/traces/<case_id>.json` and token/cost telemetry via `code/agent/usage_tracker.py`.
4. **Whole-Agent Evaluator (`code/evaluation/main.py`)**
   - Audits every scored case across **Evidence**, **Reasoning**, and **Decision** using both deterministic trace/metric verification and a Gemini LLM judge, producing `code/evaluation/evaluation.md` and updating `code/evaluation/usage_report.md`.

## Setup

1. Install Python dependencies (Python 3.9+ and `ffmpeg`/`ffprobe` required):
   ```bash
   pip install -r code/requirements.txt
   ```
2. Copy `code/.env.example` to `.env` at the repository root and set your `GEMINI_API_KEY`:
   ```bash
   cp code/.env.example .env
   ```

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
python3 code/main.py
python3 code/evaluation/main.py
```

### Sample Validation

```bash
python3 code/main.py --input dataset/sample_marketing_requests.csv --output /tmp/sample_output_pred.csv --traces-dir /tmp/sample_traces --usage-dir /tmp/sample_usage
python3 code/evaluation/main.py --input dataset/sample_marketing_requests.csv --output /tmp/sample_output_pred.csv --traces-dir /tmp/sample_traces --eval-md /tmp/sample_eval.md --usage-dir /tmp/sample_usage --compare-sample dataset/sample_output.csv
```

### Unit Tests

```bash
python3 -m unittest discover -s code/tests -v
```

## Notes on Comparisons, Costs, and Reproducibility

- **A/B Comparisons:** Completed tests in `ab_tests.sqlite` are checked for single-element isolation vs multi-element confounding and reported under `status: "analyzed"`. When questions request follow-up tests, `status: "proposed"` entries specify arms, varied/held-fixed elements, decision rules, and (when pricing/deadlines are supplied) `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline`.
- **Nondeterminism & Cost:** Low temperatures (`0.0` for creative inspection & verifier repairs, `0.1` for planning) and media-level caching minimize variance and API cost. Minor wording variation may still occur across runs in `rationale` and free-text fields. Token counts and estimated USD costs for the scored run are recorded in `evaluation/usage_report.md`.
