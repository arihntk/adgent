"""Unit tests for dataset tools, cutoff filtering, and metric computations."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import DatasetRepository
from agent.tools import EvidenceTools, evaluate_secondary_limit, select_active_outcome_snapshot


class TestEvidenceTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = DatasetRepository()
        cls.tools = EvidenceTools(cls.repo)
        cls.sample_df = cls.repo.load_requests(Path("dataset/sample_marketing_requests.csv"))
        cls.full_df = cls.repo.load_requests(Path("dataset/marketing_requests.csv"))

    def test_case_01_cutoff_and_metrics(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        self.assertIsNotNone(dossier["campaign_brief"])
        self.assertEqual(dossier["campaign_brief"]["campaign_id"], "campaign_03")
        self.assertEqual(dossier["post_cutoff_counts"]["secondary_reports"], 1)
        # Seattle ad_12 secondary report settles Jun 8, so at as_of=2026-06-05 it must be pending
        seattle_ad12 = [
            d
            for d in dossier["delivery_summaries"]
            if d["delivery"]["scope_id"] == "scope_29" and d["delivery"]["ad_id"] == "ad_12"
        ]
        self.assertTrue(len(seattle_ad12) >= 1)
        self.assertEqual(seattle_ad12[0]["requested_secondary"]["status"], "pending")

    def test_case_164_signed_vs_operational_snapshot(self) -> None:
        row = self.full_df[self.full_df["case_id"] == "case_164"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        d923 = [d for d in dossier["delivery_summaries"] if d["delivery"]["delivery_id"] == "delivery_923"][0]
        # At as_of=2026-01-29, signed reconciliation (23) is active over operational export (27),
        # and post-cutoff 2026-01-30 (13) is excluded.
        self.assertEqual(d923["qualifying_outcomes"], 23)
        self.assertEqual(d923["active_outcome_report"]["report_id"], "outcome-report_1879")
        self.assertEqual(len(d923["all_visible_outcome_reports"]), 2)

    def test_peer_delivery_resolution(self) -> None:
        row = self.full_df[self.full_df["case_id"] == "case_68"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        ref_ids = [r["delivery"]["delivery_id"] for r in dossier["referenced_and_peer_deliveries"] if r.get("found")]
        self.assertIn("delivery_1977", ref_ids)

    def test_secondary_limit_operators(self) -> None:
        res_le = evaluate_secondary_limit(1, 25, "<=", 10)
        self.assertEqual(res_le["value"], 4.0)
        self.assertTrue(res_le["meets_limit"])

        res_ge = evaluate_secondary_limit(95, 100, ">=", 90)
        self.assertEqual(res_ge["value"], 95.0)
        self.assertTrue(res_ge["meets_limit"])

        res_pend = evaluate_secondary_limit(None, 28, "<=", 10)
        self.assertEqual(res_pend["status"], "pending")
        self.assertIsNone(res_pend["meets_limit"])

    def test_select_active_outcome_prefers_signed(self) -> None:
        snaps = [
            {"report_id": "r1", "reported_on": "2026-01-26", "count": 23, "measurement_definition": "Signed reconciliation."},
            {"report_id": "r2", "reported_on": "2026-01-29", "count": 27, "measurement_definition": "Operational dashboard export."},
        ]
        active, _ = select_active_outcome_snapshot(snaps)
        self.assertEqual(active["report_id"], "r1")


if __name__ == "__main__":
    unittest.main()
