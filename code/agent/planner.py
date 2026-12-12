"""Campaign Planning Agent using Gemini + Tools + Deterministic Verification Loop."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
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
1. CUTOFF (as_of): Use ONLY reports/limits/deliveries visible at or before `as_of`. Never fund an option whose required secondary metric is `pending` or `unavailable` at `as_of`, unless the request specifies fixed projected booking options.
2. SNAPSHOTS: When multiple outcome snapshots exist by `as_of`, prefer signed reconciliations/reviews over operational dashboard exports unless told otherwise. Explain funnel vs outcome discrepancies if asked.
3. ELIGIBILITY & CAPS: Fund only `eligible=1` scopes. Respect `scope.max_spend_usd`, active `ad_limits.max_spend_usd`, shared caps, and `budget_usd`. `sum(allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd`. Note: `unallocated_budget_usd` counts rollout allocations only (do NOT subtract proposed future test costs).
4. OBJECTIVES:
   - `cost_per_outcome`: minimize spend per qualifying outcome while satisfying all secondary limits (including any extra audited rates or minimum confirmed outcome thresholds in the question).
   - `max_confirmed_outcomes`: maximize qualifying outcomes (or projected whole outcomes `floor(block_price / hist_spend * hist_outcomes)` for fixed-block bookings) within limits.
   - `net_value`: maximize `qualifying_outcomes * (unit_value - incentive_cost) - spend_usd` (or `floor(block_price * hist_outcomes / hist_spend) * (signed_contrib - incentive) - block_price` for fixed-budget reservations; leave unallocated if net value <= 0).
5. CREATIVES & TOOLS: Check `creative_inspection` for every ad. If the question mentions a specific crop (e.g. top 76%), video playback window, or visual detail you need to verify directly in pixels/frames, call `inspect_focused_media` before producing your JSON! Cite specific timestamps, image details, or copy lines in `creative_recommendations_json` and `evidence_refs_json`.
6. A/B COMPARISONS:
   - Report completed `ab_tests` as `status: "analyzed"`. State whether the comparison isolated one element or confounded multiple changes, report both arms' primary & secondary numbers, and state whether it passes the secondary limit.
   - When the request asks for a future test or creative comparison, add a `status: "proposed"` entry (`comparison_id: null`). If test pricing/capacity/deadlines are given in the question or `ad_limits`, include `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` (when a result date is specified, accounting for delivery days + reporting delay!).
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
        max_tool_rounds: int = 3,
        max_repairs: int = 2,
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
                case_id=case_id,
            )
        if name == "lookup_delivery":
            did = str(args.get("delivery_id", ""))
            res = self.tools.lookup_delivery(did, as_of=as_of)
            if res.get("found") and res.get("ad"):
                res["creative_inspection"] = self.inspector.inspect_ad(res["ad"], case_id=case_id)
            return res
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
            is_valid, errors = verify_plan(plan, dossier)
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
                is_valid, errors = verify_plan(plan, dossier)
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
