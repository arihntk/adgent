"""Unit tests for the deterministic plan verifier and CSV formatting."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import DatasetRepository
from agent.tools import EvidenceTools
from agent.verifier import compact_json, verify_plan


class TestVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = DatasetRepository()
        cls.tools = EvidenceTools(cls.repo)
        cls.sample_df = cls.repo.load_requests(Path("dataset/sample_marketing_requests.csv"))

    def _valid_sample_case_01(self) -> dict:
        return {
            "allocations_json": [
                {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55},
                {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_29"}, "allocation_usd": 110},
            ],
            "unallocated_budget_usd": 15,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_12",
                    "scope": {"scope_id": "scope_110"},
                    "primary": {"name": "cost_per_outcome", "value": 9.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "seven_day_uninstall_rate",
                        "value": 4.0,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10,
                        "meets_limit": True,
                    },
                }
            ],
            "creative_recommendations_json": [
                {
                    "ad_variant_id": "ad_13",
                    "element": "video opening",
                    "reference": "00:03-00:04",
                    "proposed_change": "Lead with the order-ahead phone shot.",
                    "source_id": "video-segment_02",
                }
            ],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_01",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["video vs text"],
                    "held_fixed": ["copy", "CTA"],
                    "finding": "Text passed at 4% uninstalls ($9/order); video failed at 12% ($6/order).",
                }
            ],
            "evidence_refs_json": [
                {"source_id": "case_01", "detail": "$180 budget and 10% uninstall cap"},
                {"source_id": "ab-test_01", "detail": "Boston comparison"},
            ],
            "rationale": "Fund Boston text up to its $55 cap and Seattle video up to its $110 cap, leaving $15 unallocated.",
        }

    def test_valid_plan_passes(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        ok, errs = verify_plan(self._valid_sample_case_01(), dossier)
        self.assertTrue(ok, f"Unexpected errors: {errs}")

    def test_catches_budget_mismatch_and_invalid_citation(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        bad = self._valid_sample_case_01()
        bad["unallocated_budget_usd"] = 999
        bad["evidence_refs_json"].append({"source_id": "secondary-report_04_FAKE", "detail": "bad"})
        ok, errs = verify_plan(bad, dossier)
        self.assertFalse(ok)
        self.assertTrue(any("Budget mismatch" in e for e in errs))
        self.assertTrue(any("invalid/post-cutoff source_id" in e for e in errs))

    def test_catches_funding_secondary_violation(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        bad = self._valid_sample_case_01()
        bad["allocations_json"] = [
            {"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 50}
        ]
        bad["unallocated_budget_usd"] = 130
        ok, errs = verify_plan(bad, dossier)
        self.assertFalse(ok)
        self.assertTrue(any("violates secondary metric limit" in e for e in errs))

    def test_compact_json_single_line(self) -> None:
        s = compact_json([{"a": 1, "b": "hi"}])
        self.assertEqual(s, '[{"a":1,"b":"hi"}]')


if __name__ == "__main__":
    unittest.main()
