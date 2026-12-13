"""Unit tests for CampaignPlannerAgent tool execution, repair loop, creative cropping, and API key hygiene."""

from __future__ import annotations

import base64
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.creative_inspector import CreativeInspector, _encode_image_bytes
from agent.db import DatasetRepository
from agent.gemini_client import GeminiClient
from agent.planner import CampaignPlannerAgent
from agent.tools import EvidenceTools
from agent.usage_tracker import UsageTracker


class _MockGeminiClient:
    """Deterministic fake GeminiClient that replays scripted responses and records payloads."""

    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def ensure_api_key(self) -> str:
        return "test-key"

    @staticmethod
    def image_part(image_bytes: bytes, mime_type: str = "image/jpeg") -> Dict[str, Any]:
        return {
            "inlineData": {
                "mimeType": mime_type,
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        }

    def generate_content(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("No more mock Gemini responses available.")
        return self._responses.pop(0)

    @staticmethod
    def extract_text(response_json: Dict[str, Any]) -> str:
        parts = response_json.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return "\n".join(p["text"] for p in parts if "text" in p).strip()

    @staticmethod
    def extract_function_calls(response_json: Dict[str, Any]) -> List[Dict[str, Any]]:
        parts = response_json.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        return [p["functionCall"] for p in parts if "functionCall" in p]


def _text_resp(obj: Any) -> Dict[str, Any]:
    txt = obj if isinstance(obj, str) else json.dumps(obj)
    return {"candidates": [{"content": {"parts": [{"text": txt}]}}]}


def _fcall_resp(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    return {"candidates": [{"content": {"parts": [{"functionCall": {"name": name, "args": args}}]}}]}


class TestPlannerMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = DatasetRepository()
        cls.tools = EvidenceTools(cls.repo)
        cls.sample_df = cls.repo.load_requests(Path("dataset/sample_marketing_requests.csv"))

    def _make_agent(self, mock_client: _MockGeminiClient, cache_path: Path) -> CampaignPlannerAgent:
        # Pre-seed creative cache entries for campaign_03 media so inspect_ad needs no live VLM call
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        dummy_rec = lambda mp, mt: {
            "media_path": mp,
            "duration_sec": 6.0 if mt == "video" else None,
            "media_type": mt,
            "summary": "Mock creative inspection.",
            "opening_scene": "Mock scene.",
            "visible_text_overlays": [],
            "product_and_setting": "Mock setting.",
            "key_visual_cues": [],
            "timeline_scenes": [],
            "potential_compliance_or_mismatch_notes": [],
        }
        cache_path.write_text(
            json.dumps(
                {
                    "media/starbucks/payment-and-rewards-1154833236943632.mp4": dummy_rec(
                        "media/starbucks/payment-and-rewards-1154833236943632.mp4", "video"
                    ),
                    "media/starbucks/scheduled-pickup-1094349916323568.mp4": dummy_rec(
                        "media/starbucks/scheduled-pickup-1094349916323568.mp4", "video"
                    ),
                    "media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg": dummy_rec(
                        "media/dunkin/app-linked-breakfast-bundle-preview-3066598337020872.jpg", "image"
                    ),
                }
            ),
            encoding="utf-8",
        )
        inspector = CreativeInspector(self.repo, client=mock_client, cache_path=cache_path)  # type: ignore[arg-type]
        return CampaignPlannerAgent(
            self.repo,
            self.tools,
            inspector,
            mock_client,  # type: ignore[arg-type]
            model="gemini-mock",
            max_tool_rounds=2,
            max_repairs=2,
        )

    def test_compute_test_feasibility_and_math_tool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent = self._make_agent(_MockGeminiClient([]), Path(td) / "cache.json")
            row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
            dossier = self.tools.assemble_case_dossier(row)

            res = agent._run_tool(
                "compute_test_feasibility_and_math",
                {
                    "arm_cost_usd": 70,
                    "num_arms": 2,
                    "setup_fee_usd": 20,
                    "available_for_test_usd": 110,
                    "start_date": "2026-07-21",
                    "delivery_days": 4,
                    "reporting_window_days": 7,
                    "result_deadline": "2026-07-28",
                },
                dossier,
            )
            self.assertEqual(res["estimated_cost_usd"], 160.0)
            self.assertFalse(res["fits_budget"])
            self.assertEqual(res["result_date"], "2026-08-01")
            self.assertFalse(res["fits_deadline"])

            # Capacity-derived delivery days + block projection + cohort stress test
            res2 = agent._run_tool(
                "compute_test_feasibility_and_math",
                {
                    "start_date": "2026-01-28",
                    "needed_per_arm": 15,
                    "available_per_arm": 34,
                    "daily_rate_per_arm": 18,
                    "reporting_window_days": 2,
                    "result_deadline": "2026-01-31",
                    "block_price_usd": 135,
                    "hist_spend_usd": 50,
                    "hist_outcomes": 8,
                    "unit_value_usd": 9.20,
                    "incentive_cost_usd": 0.55,
                    "cohort_numerator": 0,
                    "cohort_denominator": 100,
                    "extra_events": 2,
                },
                dossier,
            )
            self.assertEqual(res2["computed_delivery_days"], 1)
            self.assertTrue(res2["fits_capacity"])
            self.assertEqual(res2["result_date"], "2026-01-31")
            self.assertTrue(res2["fits_deadline"])
            self.assertEqual(res2["projected_whole_outcomes"], 21)
            self.assertEqual(res2["projected_net_value_usd"], 46.65)
            self.assertEqual(res2["cohort_rate_pct"], 2.0)

    def test_focused_image_crop_top_76_pct(self) -> None:
        img_path = Path("dataset/media/amul/nashik-scooping-parlour-1931441694681199.jpg")
        with Image.open(img_path) as orig:
            ow, oh = orig.size
        cropped_bytes = _encode_image_bytes(img_path, max_dim=2048, top_pct=76.0)
        with Image.open(io.BytesIO(cropped_bytes)) as cropped:
            cw, ch = cropped.size
        self.assertEqual(cw, ow)
        self.assertEqual(ch, int(round(oh * 0.76)))

    def test_planner_tool_loop_and_repair_loop(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        bad_plan = {
            "allocations_json": [
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            ],
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy"],
                    "finding": "Text passed at 4%.",
                },
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["A", "B"],
                    "varied": ["opening"],
                    "held_fixed": ["audience"],
                    "decision_rule": "Switch if lower CPO.",
                    "estimated_cost_usd": 50,
                    "available_for_test_usd": 180,
                    "fits_budget": True,
                },
            ],
            "evidence_refs_json": [{"source_id": "case_01", "detail": "budget"}],
            "rationale": "Plan.",
        }
        fixed_plan = json.loads(json.dumps(bad_plan))
        fixed_plan["comparisons_json"][1]["available_for_test_usd"] = 15
        fixed_plan["comparisons_json"][1]["fits_budget"] = False

        mock_client = _MockGeminiClient(
            [
                _fcall_resp(
                    "compute_test_feasibility_and_math",
                    {"arm_cost_usd": 25, "num_arms": 2, "available_for_test_usd": 15},
                ),
                _text_resp(bad_plan),
                _text_resp(fixed_plan),
            ]
        )
        with tempfile.TemporaryDirectory() as td:
            agent = self._make_agent(mock_client, Path(td) / "cache.json")
            trace = agent.plan_case(row, trace_dir=Path(td) / "traces")
            self.assertTrue(trace["final_valid"])
            self.assertEqual(len(trace["tool_calls"]), 1)
            self.assertEqual(len(trace["verifier_history"]), 2)
            self.assertFalse(trace["verifier_history"][0]["valid"])
            self.assertTrue(trace["verifier_history"][1]["valid"])

    def test_planner_tool_exhaustion_finalizes_cleanly(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        valid_plan = {
            "allocations_json": [
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            ],
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy"],
                    "finding": "Text passed.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_01", "detail": "budget"}],
            "rationale": "Plan.",
        }
        # max_tool_rounds=2 -> 3 loop iterations all returning function calls, then finalize call returns JSON
        fcall = _fcall_resp("lookup_delivery", {"delivery_id": "delivery_01"})
        mock_client = _MockGeminiClient([fcall, fcall, fcall, _text_resp(valid_plan)])
        with tempfile.TemporaryDirectory() as td:
            agent = self._make_agent(mock_client, Path(td) / "cache.json")
            trace = agent.plan_case(row)
            self.assertTrue(trace["final_valid"])
            self.assertEqual(mock_client.calls[-1]["purpose"], "planner_finalize")

    def test_gemini_client_uses_header_not_url_query_key(self) -> None:
        client = GeminiClient(api_key="SECRET_TEST_KEY_123", max_retries=1)
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1},
        }
        client._session.post = MagicMock(return_value=mock_resp)
        client.generate_content(model="gemini-2.5-flash", contents=[{"role": "user", "parts": [{"text": "hi"}]}])
        called_url = client._session.post.call_args.args[0]
        called_headers = client._session.post.call_args.kwargs["headers"]
        self.assertNotIn("SECRET_TEST_KEY_123", called_url)
        self.assertEqual(called_headers.get("x-goog-api-key"), "SECRET_TEST_KEY_123")

    def test_carousel_inspect_ad_and_focused_card(self) -> None:
        ads = self.tools.get_ads_by_ids(["ad_103"])
        ad_103 = ads[0]
        carousel_json = {
            "media_type": "carousel",
            "summary": "3-card CHAGEE carousel.",
            "opening_scene": "Card 1 shows single Da Hong Pao cup.",
            "visible_text_overlays": [],
            "product_and_setting": "Card 1: Da Hong Pao; Card 2: two Matcha cups; Card 3: ingredients.",
            "key_visual_cues": [],
            "timeline_scenes": [{"timestamp_range": "Card 1", "description": "Single cup"}],
            "potential_compliance_or_mismatch_notes": [],
        }
        mock_client = _MockGeminiClient(
            [_text_resp(carousel_json), _text_resp("Card 2 shows two Matcha Latte cups.")]
        )
        with tempfile.TemporaryDirectory() as td:
            insp = CreativeInspector(self.repo, client=mock_client, cache_path=Path(td) / "cache.json")  # type: ignore[arg-type]
            rec = insp.inspect_ad(ad_103)
            self.assertEqual(rec["media_type"], "carousel")
            first_parts = mock_client.calls[0]["contents"][0]["parts"]
            image_parts = [p for p in first_parts if "inlineData" in p]
            self.assertEqual(len(image_parts), 3)

            foc = insp.inspect_focused_media(ad_103, question="What is on Card 2?", card_index=2)
            self.assertIn("Matcha", foc["answer"])
            foc_parts = mock_client.calls[1]["contents"][0]["parts"]
            self.assertEqual(len([p for p in foc_parts if "inlineData" in p]), 1)

    def test_flash_lite_pricing_used(self) -> None:
        cost = UsageTracker.estimate_cost("gemini-3.5-flash-lite", 1_000_000, 1_000_000)
        self.assertAlmostEqual(cost, 0.50, places=4)


if __name__ == "__main__":
    unittest.main()
