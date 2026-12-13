"""Campaign Planning Agent using Gemini + Tools + Deterministic Verification Loop."""

from __future__ import annotations

import json
import math
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .creative_inspector import CreativeInspector
from .db import DatasetRepository
from .gemini_client import GeminiClient
from .tools import EvidenceTools
from .verifier import verify_plan


PLANNER_SYSTEM_PROMPT = """You are an expert marketing budget allocation and experimentation agent.
You must produce a campaign plan as ONE valid JSON object matching the exact schema below, grounded strictly in the provided evidence dossier (available up to `as_of`) and any tool calls you make.

OUTPUT JSON SCHEMA:
{
  "allocations_json": [
    {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
  ],
  "unallocated_budget_usd": 15,
  "decision_metrics_json": [
    {
      "ad_variant_id": "ad_12",
      "scope": {"scope_id": "scope_110"},
      "spend_usd": 72.0,
      "qualifying_outcomes": 8,
      "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
      "secondary": {
        "name": "seven_day_uninstall_rate",
        "value": 4.0,
        "unit": "percent",
        "status": "confirmed",
        "operator": "<=",
        "limit": 10.0,
        "meets_limit": true
      }
    }
  ],
  "creative_recommendations_json": [
    {
      "ad_variant_id": "ad_13",
      "element": "video opening",
      "reference": "00:03–00:04",
      "proposed_change": "...",
      "reason": "...",
      "source_id": "video-segment_02"
    }
  ],
  "comparisons_json": [
    {
      "status": "analyzed",
      "comparison_id": "ab-test_01",
      "arms": ["arm_01", "arm_02"],
      "varied": ["..."],
      "held_fixed": ["..."],
      "finding": "..."
    },
    {
      "status": "proposed",
      "comparison_id": null,
      "arms": ["Arm A ...", "Arm B ..."],
      "varied": ["..."],
      "held_fixed": ["..."],
      "decision_rule": "..."
    }
  ],
  "evidence_refs_json": [
    {"source_id": "case_01", "detail": "..."}
  ],
  "rationale": "Concise explanation of the plan, limits, comparisons, and what would use unallocated budget."
}

CRITICAL RULES:
1. CUTOFF (as_of) & STATUSES: Use ONLY reports/limits/deliveries visible at or before `as_of`. Never fund an option whose `primary.status` is `pending` or `unavailable` (including 0 qualifying outcomes), nor an option whose required `requested_secondary.status` is `pending` or `unavailable` at `as_of`, UNLESS:
   - the request specifies fixed projected booking options/blocks (with settled historical secondary rate), OR
   - the request explicitly evaluates an uncertainty-bound cohort (e.g., adjudicated + unresolved items) and the worst-case rate `(observed + unresolved) / denominator` meets the limit!
2. SNAPSHOTS: For outcomes, prefer signed reconciliations/reviews over operational dashboard exports or placeholders. For secondary metrics, use the latest published snapshot at `reported_on <= as_of` (if a newer re-audit is `pending`, treat the metric as `pending`). Explain funnel vs outcome discrepancies when asked.
3. ELIGIBILITY, CAPS, & BLOCKS: Fund only `eligible=1` scopes and `ad_source="campaign"` ads (NEVER `peer` ads). Respect `scope.max_spend_usd`, active `ad_limits` (`effective_on <= as_of`; do NOT enforce `ad_limits_not_yet_effective`), indivisible block prices (book full block price or 0, at most one when stated), and `budget_usd`. `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd`. `unallocated_budget_usd` counts rollout allocations only (do NOT subtract proposed future test costs).
4. OBJECTIVES & METRIC STATUS:
   - `cost_per_outcome`: minimize spend per qualifying outcome while satisfying all secondary limits (including any extra audited rates in `all_secondary_metrics`, e.g. zero live-mode misroutes, or minimum thresholds in the question). There is NO maximum CPO ceiling unless explicitly stated in the request/brief: NEVER leave an eligible, secondary-compliant, creative-compliant placement unfunded merely because its cost per outcome is higher than a secondary-failing variant or seems expensive. Always allocate budget to the best eligible, compliant placement(s) up to `scope.max_spend_usd`, active `ad_limits`, and `budget_usd`; only leave budget unallocated when remaining eligible placements are blocked by `eligible=0`, `ad_limit=0`, `pending`/`unavailable` status, secondary/extra-metric limit failure, creative/crop/language/SKU/slot mismatch, or indivisible block constraints.
   - `max_confirmed_outcomes`: maximize qualifying outcomes (or projected whole outcomes `floor(block_price * hist_outcomes / hist_spend)` for fixed-block bookings) within limits, allocating to eligible compliant placements up to caps and budget.
   - `net_value`: maximize `qualifying_outcomes * (unit_value - incentive_cost) - spend_usd` (or `floor(block_price * hist_outcomes / hist_spend) * (signed_contrib - incentive) - block_price` for fixed-budget reservations; leave unallocated if net value <= 0).
   - In `decision_metrics_json`, report `"status": "projected"` for forecasted fixed-block/reservation values (NEVER `"confirmed"` for forecasts!) and `"status": "unavailable"` with `value: null` when outcomes=0 under `cost_per_outcome`.
5. CREATIVES, CROPS, CAROUSELS, VIDEO & LANGUAGE: Check `creative_inspection` for every ad (including multi-card carousels). Whenever the question specifies an image crop (e.g. top 76%), a video playback window, a specific carousel card, or fine visual details (addresses, SKU/colorway, cup count, hand-held cutouts, text in artwork) to verify, ALWAYS call `inspect_focused_media` before producing your JSON! Also check `ad_copy` language against `scope.language` / `scope.audience` and any creative/copy/production rules in the question or `ad_limits`. If an ad violates a creative/SKU/crop/language/production requirement (e.g., wrong store address when crop is disallowed, wrong colorway/cup count, wrong language), DO NOT fund it—leave budget unallocated if no compliant ad exists. Cite specific timestamps, image details, or copy lines in `creative_recommendations_json` and `evidence_refs_json`.
6. A/B COMPARISONS & PROPOSED TESTS:
   - Report all completed `ab_tests` as `status: "analyzed"`. Use `arm_summaries` and per-delivery `scope_eligible`/`scope_audience` to check whether multi-delivery arms share an eligible comparable scope (do NOT pool an ineligible/open-prospecting delivery into an eligible arm). State whether the test isolated one element or confounded multiple changes, report both arms' primary & secondary numbers, and state whether they pass the secondary limit.
   - When the request asks for a future test or creative comparison, add a `status: "proposed"` entry (`comparison_id: null`). ALWAYS call `compute_test_feasibility_and_math` to calculate exact `estimated_cost_usd`, `fits_budget`, `fits_deadline`, block projections, or stress-test rates! Whenever test prices are given or `estimated_cost_usd` is included, you MUST include ALL THREE fields in the proposed comparison object: `estimated_cost_usd`, `available_for_test_usd` (MUST equal `unallocated_budget_usd`), and `fits_budget` (`unallocated_budget_usd >= estimated_cost_usd`). For deadline checks: `delivery_days = ceil(needed_per_arm / daily_rate_per_arm)` (if rate is given), `result_date = start_date + delivery_days + reporting_window_days` (start_date is day zero), and `fits_deadline = (result_date <= result_deadline)`. When `fits_deadline` is computed, include `start_date`, `delivery_days`, `reporting_window_days`, `result_deadline`, and `fits_deadline` in the proposed comparison object.
7. CITATIONS: Every `source_id` in `evidence_refs_json` and `creative_recommendations_json` MUST be an exact ID from the dossier (`case_XX`, `campaign_XX`, `scope_XX`, `ad_XX`, `ad-limit_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ab-test_XX`, `video-segment_XX`).
8. FORMAT: Output ONLY raw JSON (no markdown fences, no commentary outside JSON). Use `[]` for empty arrays and `null` for unknown/pending numbers, `0` for measured zeros."""


TOOL_DECLARATIONS = [
    {
        "functionDeclarations": [
            {
                "name": "inspect_focused_media",
                "description": (
                    "Inspect an ad's image (optionally cropped to top N% of height) or a specific video timestamp "
                    "window using vision to verify fine details, text visibility, or playback segments."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "ad_id": {"type": "STRING", "description": "Ad ID to inspect, e.g. ad_71"},
                        "question": {"type": "STRING", "description": "Specific visual question to answer."},
                        "top_pct": {
                            "type": "NUMBER",
                            "description": "For images: crop to top N percent of image height (1-100). Default 100.",
                        },
                        "start_sec": {"type": "NUMBER", "description": "For videos: window start in seconds."},
                        "end_sec": {"type": "NUMBER", "description": "For videos: window end in seconds."},
                        "card_index": {"type": "INTEGER", "description": "For carousels: optional 1-based card number to zoom in on."},
                    },
                    "required": ["ad_id", "question"],
                },
            },
            {
                "name": "lookup_delivery",
                "description": "Look up a specific delivery_id (e.g. peer or historical delivery_XXXX) and its reports.",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "delivery_id": {"type": "STRING", "description": "Delivery ID, e.g. delivery_1977"}
                    },
                    "required": ["delivery_id"],
                },
            },
            {
                "name": "compute_test_feasibility_and_math",
                "description": (
                    "Exact Python calculator for A/B test cost & calendar deadline feasibility, fixed-block "
                    "outcome/net-value projections, and cohort stress-test / worst-case rates."
                ),
                "parameters": {
                    "type": "OBJECT",
                    "properties": {
                        "arm_cost_usd": {"type": "NUMBER", "description": "Media cost per arm in USD."},
                        "num_arms": {"type": "INTEGER", "description": "Number of test arms (default 2)."},
                        "setup_fee_usd": {"type": "NUMBER", "description": "One-time setup fee in USD (default 0)."},
                        "available_for_test_usd": {"type": "NUMBER", "description": "Unallocated rollout budget left for test."},
                        "start_date": {"type": "STRING", "description": "Test start date YYYY-MM-DD (day zero)."},
                        "delivery_days": {"type": "INTEGER", "description": "Full delivery days (if given directly)."},
                        "needed_per_arm": {"type": "INTEGER", "description": "Required recipients/users per arm."},
                        "available_per_arm": {"type": "INTEGER", "description": "Total available recipients/users per arm."},
                        "daily_rate_per_arm": {"type": "INTEGER", "description": "Max users assigned per arm per day."},
                        "reporting_window_days": {"type": "INTEGER", "description": "Post-delivery review/reporting days."},
                        "result_deadline": {"type": "STRING", "description": "Required result deadline YYYY-MM-DD."},
                        "block_price_usd": {"type": "NUMBER", "description": "Fixed block / reservation price in USD."},
                        "hist_spend_usd": {"type": "NUMBER", "description": "Historical delivery spend in USD."},
                        "hist_outcomes": {"type": "NUMBER", "description": "Historical qualifying outcomes."},
                        "unit_value_usd": {"type": "NUMBER", "description": "Signed contribution/value per outcome in USD."},
                        "incentive_cost_usd": {"type": "NUMBER", "description": "Per-outcome incentive cost in USD (default 0)."},
                        "cohort_numerator": {"type": "NUMBER", "description": "Observed secondary numerator."},
                        "cohort_denominator": {"type": "NUMBER", "description": "Observed secondary denominator."},
                        "extra_events": {"type": "NUMBER", "description": "Additional events or unresolved items to add (default 0)."},
                    },
                },
            },
        ]
    }
]


def _extract_json_object(raw_text: str) -> Dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _compact_dossier_for_prompt(
    dossier: Dict[str, Any],
    creative_map: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a token-efficient, lossless representation of the case dossier."""
    ads_compact = []
    for ad_id, ad in sorted(dossier["ads"].items()):
        ads_compact.append(
            {
                "ad_id": ad_id,
                "ad_source": ad.get("ad_source"),
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "creative_inspection": creative_map.get(ad_id),
            }
        )

    ref_compact = []
    for ref in dossier.get("referenced_and_peer_deliveries", []):
        if not ref.get("found"):
            continue
        ad_obj = ref.get("ad") or {}
        ref_compact.append(
            {
                "delivery": ref["delivery"],
                "scope": ref.get("scope"),
                "ad": {
                    **ad_obj,
                    "creative_inspection": creative_map.get(ad_obj.get("ad_id", "")),
                },
                "outcome_reports": ref.get("outcome_reports", []),
                "secondary_reports": ref.get("secondary_reports", []),
                "video_segments": ref.get("video_segments", []),
            }
        )

    return {
        "request": dossier["request"],
        "campaign_brief": dossier["campaign_brief"]["content"] if dossier.get("campaign_brief") else None,
        "scopes": dossier["scopes"],
        "ads": ads_compact,
        "ad_limits_visible": dossier["ad_limits_visible"],
        "delivery_summaries": dossier["delivery_summaries"],
        "pair_summaries": dossier.get("pair_summaries", []),
        "uncertainty_cohort_bounds": dossier.get("uncertainty_cohort_bounds"),
        "ab_tests": dossier["ab_tests"],
        "referenced_and_peer_deliveries": ref_compact,
        "post_cutoff_hidden_counts": dossier["post_cutoff_counts"],
    }


class CampaignPlannerAgent:
    """End-to-end tool-calling & self-verifying campaign planning agent."""

    def __init__(
        self,
        repo: DatasetRepository,
        tools: EvidenceTools,
        inspector: CreativeInspector,
        client: GeminiClient,
        model: Optional[str] = None,
        max_tool_rounds: int = 4,
        max_repairs: int = 3,
    ) -> None:
        self.repo = repo
        self.tools = tools
        self.inspector = inspector
        self.client = client
        self.model = model or os.environ.get("GEMINI_PLANNER_MODEL", "gemini-2.5-flash")
        self.max_tool_rounds = max_tool_rounds
        self.max_repairs = max_repairs

    def _run_tool(
        self,
        name: str,
        args: Dict[str, Any],
        dossier: Dict[str, Any],
    ) -> Dict[str, Any]:
        case_id = dossier["request"]["case_id"]
        as_of = dossier["request"]["as_of"]
        if name == "inspect_focused_media":
            ad_id = args.get("ad_id", "")
            ad_row = dossier["ads"].get(ad_id)
            if not ad_row:
                rows = self.tools.get_ads_by_ids([ad_id])
                ad_row = rows[0] if rows else None
            if not ad_row:
                return {"error": f"Unknown ad_id {ad_id}"}
            return self.inspector.inspect_focused_media(
                ad_row,
                question=str(args.get("question", "")),
                top_pct=float(args.get("top_pct", 100.0)),
                start_sec=float(args.get("start_sec", 0.0)),
                end_sec=float(args["end_sec"]) if args.get("end_sec") is not None else None,
                card_index=int(args["card_index"]) if args.get("card_index") is not None else None,
                case_id=case_id,
            )
        if name == "lookup_delivery":
            did = str(args.get("delivery_id", ""))
            res = self.tools.lookup_delivery(did, as_of=as_of)
            if res.get("found") and res.get("ad"):
                res["creative_inspection"] = self.inspector.inspect_ad(res["ad"], case_id=case_id)
            return res
        if name == "compute_test_feasibility_and_math":
            out: Dict[str, Any] = {}
            if args.get("arm_cost_usd") is not None:
                arm_c = float(args["arm_cost_usd"])
                n_arms = int(args.get("num_arms") or 2)
                fee = float(args.get("setup_fee_usd") or 0.0)
                est = round(arm_c * n_arms + fee, 2)
                out["estimated_cost_usd"] = est
                if args.get("available_for_test_usd") is not None:
                    avail = float(args["available_for_test_usd"])
                    out["available_for_test_usd"] = avail
                    out["fits_budget"] = avail >= est - 1e-6
                    out["budget_margin_usd"] = round(avail - est, 2)

            del_days = args.get("delivery_days")
            if del_days is None and args.get("needed_per_arm") is not None and args.get("daily_rate_per_arm"):
                del_days = math.ceil(float(args["needed_per_arm"]) / float(args["daily_rate_per_arm"]))
                out["computed_delivery_days"] = del_days
            if args.get("needed_per_arm") is not None and args.get("available_per_arm") is not None:
                out["fits_capacity"] = int(args["available_per_arm"]) >= int(args["needed_per_arm"])

            if args.get("start_date") and del_days is not None and args.get("reporting_window_days") is not None:
                try:
                    s_dt = date.fromisoformat(str(args["start_date"]))
                    rep_days = int(args["reporting_window_days"])
                    r_dt = s_dt + timedelta(days=int(del_days) + rep_days)
                    out["delivery_days_used"] = int(del_days)
                    out["reporting_window_days_used"] = rep_days
                    out["result_date"] = r_dt.isoformat()
                    if args.get("result_deadline"):
                        dl_dt = date.fromisoformat(str(args["result_deadline"]))
                        out["result_deadline"] = dl_dt.isoformat()
                        out["fits_deadline"] = r_dt <= dl_dt
                        out["days_margin"] = (dl_dt - r_dt).days
                except ValueError as exc:
                    out["date_error"] = str(exc)

            if args.get("block_price_usd") is not None and args.get("hist_spend_usd") and args.get("hist_outcomes") is not None:
                bp = float(args["block_price_usd"])
                hs = float(args["hist_spend_usd"])
                ho = float(args["hist_outcomes"])
                proj_out = math.floor(bp * ho / hs)
                out["projected_whole_outcomes"] = proj_out
                if args.get("unit_value_usd") is not None:
                    uv = float(args["unit_value_usd"])
                    inc = float(args.get("incentive_cost_usd") or 0.0)
                    out["projected_net_value_usd"] = round(proj_out * (uv - inc) - bp, 2)

            if args.get("cohort_numerator") is not None and args.get("cohort_denominator"):
                num = float(args["cohort_numerator"]) + float(args.get("extra_events") or 0.0)
                den = float(args["cohort_denominator"])
                out["cohort_rate_pct"] = round(100.0 * num / den, 2)

            return out
        return {"error": f"Unknown tool: {name}"}

    def plan_case(self, request_row: Dict[str, Any], trace_dir: Optional[Path] = None) -> Dict[str, Any]:
        case_id = str(request_row["case_id"])
        dossier = self.tools.assemble_case_dossier(request_row)

        # Gather cached/live creative inspections for all ads in the case + referenced/peer ads
        creative_map: Dict[str, Dict[str, Any]] = {}
        for ad_id, ad_row in dossier["ads"].items():
            creative_map[ad_id] = self.inspector.inspect_ad(ad_row, case_id=case_id)
        for ref in dossier.get("referenced_and_peer_deliveries", []):
            if ref.get("found") and ref.get("ad"):
                rad = ref["ad"]
                if rad["ad_id"] not in creative_map:
                    creative_map[rad["ad_id"]] = self.inspector.inspect_ad(rad, case_id=case_id)

        compact_payload = _compact_dossier_for_prompt(dossier, creative_map)
        prompt_text = (
            "Analyze the evidence dossier below and produce the campaign plan JSON.\n\n"
            f"CASE DOSSIER:\n{json.dumps(compact_payload, ensure_ascii=False)}"
        )

        contents: List[Dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt_text}]}]
        tool_call_log: List[Dict[str, Any]] = []
        raw_response_text = ""

        # Agent tool-calling loop
        for _ in range(self.max_tool_rounds + 1):
            resp = self.client.generate_content(
                model=self.model,
                contents=contents,
                system_instruction=PLANNER_SYSTEM_PROMPT,
                temperature=0.1,
                max_output_tokens=8192,
                tools=TOOL_DECLARATIONS,
                purpose="planner",
                case_id=case_id,
            )
            fcalls = self.client.extract_function_calls(resp)
            if fcalls:
                model_parts = resp["candidates"][0]["content"]["parts"]
                contents.append({"role": "model", "parts": model_parts})
                tool_response_parts = []
                for fc in fcalls:
                    tname = fc["name"]
                    targs = fc.get("args") or {}
                    tresult = self._run_tool(tname, targs, dossier)
                    tool_call_log.append({"tool": tname, "args": targs, "result": tresult})
                    tool_response_parts.append(
                        {
                            "functionResponse": {
                                "name": tname,
                                "response": {"result": tresult},
                            }
                        }
                    )
                contents.append({"role": "user", "parts": tool_response_parts})
                continue

            raw_response_text = self.client.extract_text(resp)
            break

        if not raw_response_text:
            final_resp = self.client.generate_content(
                model=self.model,
                contents=contents,
                system_instruction=PLANNER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.1,
                max_output_tokens=8192,
                purpose="planner_finalize",
                case_id=case_id,
            )
            raw_response_text = self.client.extract_text(final_resp)

        # Parse JSON (with structured fallback repair if needed)
        parse_error: Optional[str] = None
        plan: Optional[Dict[str, Any]] = None
        try:
            plan = _extract_json_object(raw_response_text)
        except Exception as exc:
            parse_error = f"Invalid JSON output: {exc}"

        verifier_history: List[Dict[str, Any]] = []
        is_valid = False
        errors: List[str] = [parse_error] if parse_error else []

        if plan is not None:
            is_valid, errors = verify_plan(plan, dossier, tool_calls=tool_call_log)
        verifier_history.append({"attempt": 0, "valid": is_valid, "errors": errors})

        # Repair loop if verifier detects invariant or schema errors
        for repair_idx in range(1, self.max_repairs + 1):
            if is_valid:
                break
            repair_msg = (
                "Your previous output failed deterministic verification with these errors:\n"
                + "\n".join(f"- {e}" for e in errors)
                + "\n\nFix ALL listed issues strictly using only facts from the dossier and return ONLY valid JSON."
            )
            contents.append({"role": "model", "parts": [{"text": raw_response_text or "{}"}]})
            contents.append({"role": "user", "parts": [{"text": repair_msg}]})

            rep_resp = self.client.generate_content(
                model=self.model,
                contents=contents,
                system_instruction=PLANNER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.0,
                max_output_tokens=8192,
                purpose="repair",
                case_id=case_id,
            )
            raw_response_text = self.client.extract_text(rep_resp)
            try:
                plan = _extract_json_object(raw_response_text)
                is_valid, errors = verify_plan(plan, dossier, tool_calls=tool_call_log)
            except Exception as exc:
                plan = None
                is_valid = False
                errors = [f"Repair JSON parse error: {exc}"]
            verifier_history.append({"attempt": repair_idx, "valid": is_valid, "errors": errors})

        if plan is None:
            raise RuntimeError(f"Failed to produce valid JSON plan for {case_id}: {errors}")

        trace_record = {
            "case_id": case_id,
            "campaign_id": dossier["request"]["campaign_id"],
            "as_of": dossier["request"]["as_of"],
            "model": self.model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "retrieved_sources": {
                "scope_ids": [s["scope_id"] for s in dossier["scopes"]],
                "delivery_ids": [d["delivery"]["delivery_id"] for d in dossier["delivery_summaries"]],
                "ab_test_ids": [a["comparison_id"] for a in dossier["ab_tests"]],
                "ad_ids": sorted(dossier["ads"].keys()),
                "ad_limit_ids": [l["limit_id"] for l in dossier["ad_limits_visible"]],
                "post_cutoff_excluded": dossier["post_cutoff_counts"],
                "valid_source_ids": dossier["valid_source_ids"],
            },
            "creative_inspections": creative_map,
            "tool_calls": tool_call_log,
            "verifier_history": verifier_history,
            "final_valid": is_valid,
            "final_plan": plan,
        }
        if trace_dir is not None:
            trace_dir.mkdir(parents=True, exist_ok=True)
            (trace_dir / f"{case_id}.json").write_text(
                json.dumps(trace_record, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return trace_record
