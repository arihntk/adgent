"""Unit tests for dataset tools, cutoff filtering, and metric computations."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import DatasetRepository
from agent.tools import (
    EvidenceTools,
    evaluate_secondary_limit,
    select_active_outcome_snapshot,
    select_active_secondary_snapshot,
)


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

    def test_case_189_newer_pending_secondary_supersedes_older_settled(self) -> None:
        row = self.full_df[self.full_df["case_id"] == "case_189"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        d947 = [d for d in dossier["delivery_summaries"] if d["delivery"]["delivery_id"] == "delivery_947"][0]
        self.assertEqual(d947["requested_secondary"]["status"], "pending")
        self.assertEqual(d947["requested_secondary"]["active_report"]["report_id"], "secondary-report_2517")

        # Same-date tie still prefers settled over pending
        tie_snaps = [
            {"report_id": "s1", "reported_on": "2026-11-12", "numerator": None, "denominator": 10},
            {"report_id": "s2", "reported_on": "2026-11-12", "numerator": 9, "denominator": 10},
        ]
        active_tie, _ = select_active_secondary_snapshot(tie_snaps)
        self.assertEqual(active_tie["report_id"], "s2")

    def test_case_412_vs_219_ab_arm_pooling_and_eligibility(self) -> None:
        r412 = self.full_df[self.full_df["case_id"] == "case_412"].iloc[0].to_dict()
        d412 = self.tools.assemble_case_dossier(r412)
        arm2_412 = d412["ab_tests"][0]["arm_summaries"]["arm_02"]
        self.assertTrue(arm2_412["same_scope"])
        self.assertTrue(arm2_412["all_deliveries_eligible"])
        self.assertEqual(arm2_412["total_qualifying_outcomes"], 192)
        self.assertAlmostEqual(arm2_412["pooled_cost_per_outcome"], 4.58, places=2)

        r219 = self.full_df[self.full_df["case_id"] == "case_219"].iloc[0].to_dict()
        d219 = self.tools.assemble_case_dossier(r219)
        arm2_219 = d219["ab_tests"][0]["arm_summaries"]["arm_02"]
        self.assertFalse(arm2_219["same_scope"])
        self.assertFalse(arm2_219["all_deliveries_eligible"])

    def test_case_62_future_effective_ad_limit_not_active(self) -> None:
        row = self.full_df[self.full_df["case_id"] == "case_62"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        d_ad135 = [d for d in dossier["delivery_summaries"] if d["delivery"]["ad_id"] == "ad_135"][0]
        self.assertEqual(d_ad135["latest_effective_ad_limit"]["limit_id"], "ad-limit_138")
        self.assertEqual(d_ad135["latest_effective_ad_limit"]["max_spend_usd"], 0.0)
        self.assertEqual(len(d_ad135["ad_limits_not_yet_effective"]), 1)
        self.assertEqual(d_ad135["ad_limits_not_yet_effective"][0]["limit_id"], "ad-limit_139")

    def test_lookup_delivery_respects_as_of_cutoff(self) -> None:
        res = self.tools.lookup_delivery("delivery_1977", as_of="2020-01-01")
        self.assertFalse(res["found"])

    def test_case_34_video_segment_enrichment(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_34"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        segs = dossier["delivery_summaries"][0]["video_segments"]
        self.assertTrue(len(segs) >= 2)
        self.assertIn("timestamp_range", segs[0])
        self.assertIn("cta_clicks_per_100_starts", segs[0])

    def test_case_59_470_per_ad_contribution_and_block_projection(self) -> None:
        r59 = self.full_df[self.full_df["case_id"] == "case_59"].iloc[0].to_dict()
        d59 = self.tools.assemble_case_dossier(r59)
        by_ad_59 = {ds["delivery"]["ad_id"]: ds for ds in d59["delivery_summaries"] if ds["scope_eligible"]}
        self.assertEqual(by_ad_59["ad_101"]["block_projection"]["projected_whole_outcomes"], 21)
        self.assertAlmostEqual(by_ad_59["ad_101"]["block_projection"]["projected_net_value_usd"], 46.65, places=2)
        self.assertEqual(by_ad_59["ad_102"]["block_projection"]["projected_whole_outcomes"], 28)
        self.assertAlmostEqual(by_ad_59["ad_102"]["block_projection"]["projected_net_value_usd"], 26.0, places=2)

        r470 = self.full_df[self.full_df["case_id"] == "case_470"].iloc[0].to_dict()
        d470 = self.tools.assemble_case_dossier(r470)
        by_ad_470 = {ds["delivery"]["ad_id"]: ds for ds in d470["delivery_summaries"] if ds["scope_eligible"]}
        self.assertLess(by_ad_470["ad_101"]["block_projection"]["projected_net_value_usd"], 0)
        self.assertLess(by_ad_470["ad_102"]["block_projection"]["projected_net_value_usd"], 0)

    def test_case_642_643_uncertainty_cohort_bounds(self) -> None:
        r642 = self.full_df[self.full_df["case_id"] == "case_642"].iloc[0].to_dict()
        d642 = self.tools.assemble_case_dossier(r642)
        self.assertEqual(d642["uncertainty_cohort_bounds"]["best_case_rate_pct"], 0.0)
        self.assertEqual(d642["uncertainty_cohort_bounds"]["worst_case_rate_pct"], 2.0)
        self.assertTrue(d642["uncertainty_cohort_bounds"]["worst_case_meets_limit"])

        r643 = self.full_df[self.full_df["case_id"] == "case_643"].iloc[0].to_dict()
        d643 = self.tools.assemble_case_dossier(r643)
        self.assertEqual(d643["uncertainty_cohort_bounds"]["best_case_rate_pct"], 1.0)
        self.assertEqual(d643["uncertainty_cohort_bounds"]["worst_case_rate_pct"], 3.0)
        self.assertFalse(d643["uncertainty_cohort_bounds"]["worst_case_meets_limit"])

    def test_carousel_media_paths_resolved(self) -> None:
        ads = {a["ad_id"]: a for a in self.tools.get_ads_by_ids(["ad_33", "ad_103"])}
        p33 = self.repo.resolve_media_paths(ads["ad_33"]["media_path"])
        p103 = self.repo.resolve_media_paths(ads["ad_103"]["media_path"])
        self.assertEqual(len(p33), 8)
        self.assertEqual(len(p103), 3)


if __name__ == "__main__":
    unittest.main()
