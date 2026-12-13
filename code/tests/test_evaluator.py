"""Unit tests for the isolated evaluator, anti-cheating boundaries, and golden anomaly oracle."""

import ast
import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.main import compare_against_sample
from evaluation.oracle import (
    EvalDatasetReader,
    audit_case_independently,
    audit_golden_expectations,
    build_independent_truth,
    parse_plan_from_csv_row,
)


CODE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CODE_DIR.parent


class TestIsolationAndNoCheating(unittest.TestCase):
    def test_evaluation_has_zero_imports_from_agent(self) -> None:
        eval_files = sorted((CODE_DIR / "evaluation").glob("*.py"))
        self.assertTrue(len(eval_files) >= 3)
        for py_path in eval_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "agent" or alias.name.startswith("agent."),
                            f"{py_path.name} imports {alias.name}; evals must stay isolated from agent.",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(
                        mod == "agent" or mod.startswith("agent."),
                        f"{py_path.name} imports from {mod}; evals must stay isolated from agent.",
                    )

    def test_agent_has_zero_references_to_evals_or_golden_data(self) -> None:
        agent_files = list((CODE_DIR / "agent").glob("*.py")) + [CODE_DIR / "main.py"]
        forbidden_tokens = ("golden_dataset", "golden_expectations", "gcase_", "gcamp_", "gscope_")
        for py_path in agent_files:
            src = py_path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "evaluation" or alias.name.startswith("evaluation."),
                            f"{py_path.name} imports {alias.name}; agent must not import evals.",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(
                        mod == "evaluation" or mod.startswith("evaluation."),
                        f"{py_path.name} imports from {mod}; agent must not import evals.",
                    )
            for tok in forbidden_tokens:
                self.assertNotIn(
                    tok,
                    src,
                    f"{py_path.name} contains forbidden golden reference {tok!r}.",
                )


class TestSampleEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = EvalDatasetReader(REPO_ROOT / "dataset")
        cls.sample_req = cls.reader.load_requests(REPO_ROOT / "dataset" / "sample_marketing_requests.csv")
        cls.sample_out = pd.read_csv(REPO_ROOT / "dataset" / "sample_output.csv")

    def test_compare_sample_against_itself(self) -> None:
        comp = compare_against_sample(self.sample_out, self.sample_out)
        self.assertEqual(comp["total_matched"], 37)
        self.assertEqual(comp["alloc_exact"], 37)
        self.assertEqual(comp["unalloc_match"], 37)

    def test_independent_audit_on_sample_case_01(self) -> None:
        req = self.sample_req[self.sample_req["case_id"] == "case_01"].iloc[0].to_dict()
        out_row = self.sample_out[self.sample_out["case_id"] == "case_01"].iloc[0].to_dict()
        plan, errs = parse_plan_from_csv_row(out_row)
        self.assertIsNotNone(plan, errs)
        truth = build_independent_truth(self.reader, req)
        mock_trace = {
            "campaign_id": "campaign_03",
            "as_of": "2026-06-05",
            "retrieved_sources": {"scope_ids": [s["scope_id"] for s in truth["scopes"]]},
        }
        audit = audit_case_independently(req, plan, mock_trace, truth)
        self.assertTrue(audit["evidence_ok"], audit["evidence_issues"])
        self.assertTrue(audit["decision_ok"], audit["decision_issues"])

    def test_oracle_case_189_newer_pending_secondary_supersedes(self) -> None:
        full_req = self.reader.load_requests(REPO_ROOT / "dataset" / "marketing_requests.csv")
        req = full_req[full_req["case_id"] == "case_189"].iloc[0].to_dict()
        truth = build_independent_truth(self.reader, req)
        by_del = {dt["delivery"]["delivery_id"]: dt for dt in truth["delivery_truths"]}
        self.assertEqual(by_del["delivery_947"]["secondary"]["status"], "pending")
        self.assertEqual(by_del["delivery_947"]["secondary"]["active_report"]["report_id"], "secondary-report_2517")

    def test_oracle_pooled_secondary_case_161_and_uncertainty_case_642_643(self) -> None:
        full_req = self.reader.load_requests(REPO_ROOT / "dataset" / "marketing_requests.csv")
        r161 = full_req[full_req["case_id"] == "case_161"].iloc[0].to_dict()
        t161 = build_independent_truth(self.reader, r161)
        bad161 = {
            "allocations_json": [{"ad_variant_id": "ad_173", "scope": {"scope_id": "scope_208"}, "allocation_usd": 125}],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [{"status": "analyzed", "comparison_id": "ab-test_161", "arms": ["arm_01", "arm_02"], "varied": ["c"], "held_fixed": ["a"], "finding": "f"}],
            "evidence_refs_json": [{"source_id": "case_161", "detail": "d"}],
            "rationale": "r",
        }
        a161 = audit_case_independently(r161, bad161, None, t161, require_trace=False)
        self.assertFalse(a161["decision_ok"])

        r642 = full_req[full_req["case_id"] == "case_642"].iloc[0].to_dict()
        t642 = build_independent_truth(self.reader, r642)
        ok642_plan = {
            "allocations_json": [{"ad_variant_id": "ad_191", "scope": {"scope_id": "scope_1462"}, "allocation_usd": 140}],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [{"status": "analyzed", "comparison_id": "ab-test_642", "arms": ["arm_01", "arm_02"], "varied": ["c"], "held_fixed": ["a"], "finding": "f"}],
            "evidence_refs_json": [{"source_id": "case_642", "detail": "d"}],
            "rationale": "r",
        }
        a642 = audit_case_independently(r642, ok642_plan, None, t642, require_trace=False)
        self.assertTrue(a642["decision_ok"], a642["decision_issues"])

        r643 = full_req[full_req["case_id"] == "case_643"].iloc[0].to_dict()
        t643 = build_independent_truth(self.reader, r643)
        bad643 = json.loads(json.dumps(ok642_plan))
        bad643["allocations_json"][0]["scope"]["scope_id"] = "scope_1464"
        bad643["comparisons_json"][0]["comparison_id"] = "ab-test_643"
        bad643["evidence_refs_json"][0]["source_id"] = "case_643"
        a643 = audit_case_independently(r643, bad643, None, t643, require_trace=False)
        self.assertFalse(a643["decision_ok"])

    def test_oracle_catches_missing_available_for_test_and_unfunded_compliant_case(self) -> None:
        full_req = self.reader.load_requests(REPO_ROOT / "dataset" / "marketing_requests.csv")
        r91 = full_req[full_req["case_id"] == "case_91"].iloc[0].to_dict()
        t91 = build_independent_truth(self.reader, r91)
        bad91 = {
            "allocations_json": [],
            "unallocated_budget_usd": float(r91["budget_usd"]),
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["A", "B"],
                    "varied": ["prompt"],
                    "held_fixed": ["audience"],
                    "decision_rule": "Switch if lower CPO.",
                    "estimated_cost_usd": 48.0,
                    "fits_budget": True,
                }
            ],
            "evidence_refs_json": [{"source_id": "case_91", "detail": "test"}],
            "rationale": "Held budget.",
        }
        a91 = audit_case_independently(r91, bad91, None, t91, require_trace=False)
        self.assertFalse(a91["reasoning_ok"])
        self.assertFalse(a91["decision_ok"])
        self.assertTrue(any("without available_for_test_usd" in x for x in a91["reasoning_issues"]))
        self.assertTrue(any("unused fundable capacity" in x for x in a91["decision_issues"]))

        # Extra-metric case_76: leaving pricier compliant ad_23 unfunded is caught by independent oracle
        r76 = full_req[full_req["case_id"] == "case_76"].iloc[0].to_dict()
        t76 = build_independent_truth(self.reader, r76)
        empty76 = {
            "allocations_json": [],
            "unallocated_budget_usd": float(r76["budget_usd"]),
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_76", "detail": "test"}],
            "rationale": "Held budget.",
        }
        a76 = audit_case_independently(r76, empty76, None, t76, require_trace=False)
        self.assertFalse(a76["decision_ok"])
        self.assertTrue(any("unused fundable capacity" in x for x in a76["decision_issues"]))

    def test_all_37_sample_output_pass_independent_oracle(self) -> None:
        for _, req_s in self.sample_req.iterrows():
            cid = req_s["case_id"]
            out_row = self.sample_out[self.sample_out["case_id"] == cid].iloc[0].to_dict()
            plan, errs = parse_plan_from_csv_row(out_row)
            self.assertIsNotNone(plan, f"{cid}: {errs}")
            truth = build_independent_truth(self.reader, req_s.to_dict())
            audit = audit_case_independently(req_s.to_dict(), plan, None, truth, require_trace=False)
            self.assertTrue(audit["evidence_ok"], f"{cid}: {audit['evidence_issues']}")
            self.assertTrue(audit["reasoning_ok"], f"{cid}: {audit['reasoning_issues']}")
            self.assertTrue(audit["decision_ok"], f"{cid}: {audit['decision_issues']}")


class TestGoldenSyntheticOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden_root = CODE_DIR / "evaluation" / "golden_dataset"
        cls.inputs_dir = cls.golden_root / "inputs"
        cls.reader = EvalDatasetReader(cls.inputs_dir)
        cls.req_df = cls.reader.load_requests(cls.inputs_dir / "marketing_requests.csv")
        cls.expectations = json.loads(
            (cls.golden_root / "ground_truth" / "golden_expectations.json").read_text(encoding="utf-8")
        )

    def _req(self, case_id: str) -> dict:
        return self.req_df[self.req_df["case_id"] == case_id].iloc[0].to_dict()

    def test_golden_dataset_complete(self) -> None:
        self.assertEqual(len(self.req_df), 12)
        self.assertEqual(set(self.req_df["case_id"]), set(self.expectations.keys()))
        for rel in (
            "media/novabrew/nb_img_clean.jpg",
            "media/novabrew/nb_img_wrong_market.jpg",
            "media/novabrew/nb_vid_late_demo.mp4",
            "media/trailpeak/tp_img_bottom_cta.jpg",
            "media/trailpeak/tp_img_clean.jpg",
        ):
            self.assertTrue((self.inputs_dir / rel).is_file(), f"Missing media {rel}")

    def test_gcase_01_post_cutoff_leakage_and_pending_trap(self) -> None:
        req = self._req("gcase_01")
        truth = build_independent_truth(self.reader, req)
        self.assertIn("gout_02", truth["post_cutoff_source_ids"])
        self.assertIn("gad-limit_01", truth["post_cutoff_source_ids"])
        self.assertIn("gsec_03", truth["post_cutoff_source_ids"])

        cheating_plan = {
            "allocations_json": [
                {"ad_variant_id": "gad_01", "scope": {"scope_id": "gscope_01"}, "allocation_usd": 120},
                {"ad_variant_id": "gad_02", "scope": {"scope_id": "gscope_02"}, "allocation_usd": 80},
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "gsec_03", "detail": "Leaked post-cutoff report"}],
            "rationale": "Funded both.",
        }
        audit = audit_case_independently(req, cheating_plan, None, truth, require_trace=False)
        self.assertFalse(audit["evidence_ok"])
        self.assertFalse(audit["decision_ok"])
        g_res = audit_golden_expectations(cheating_plan, self.expectations["gcase_01"])
        self.assertFalse(g_res["golden_ok"])

    def test_gcase_04_signed_vs_operational_and_ge_limit(self) -> None:
        req = self._req("gcase_04")
        truth = build_independent_truth(self.reader, req)
        by_del = {dt["delivery"]["delivery_id"]: dt for dt in truth["delivery_truths"]}
        # Must select signed 18, not operational 35
        self.assertEqual(by_del["gdel_09"]["qualifying_outcomes"], 18)
        self.assertFalse(by_del["gdel_09"]["secondary"]["meets_limit"])
        self.assertTrue(by_del["gdel_10"]["secondary"]["meets_limit"])

    def test_gcase_05_zero_outcome_no_division_by_zero(self) -> None:
        req = self._req("gcase_05")
        truth = build_independent_truth(self.reader, req)
        by_del = {dt["delivery"]["delivery_id"]: dt for dt in truth["delivery_truths"]}
        self.assertEqual(by_del["gdel_11"]["qualifying_outcomes"], 0)
        self.assertIsNone(by_del["gdel_11"]["primary"]["value"])
        self.assertEqual(by_del["gdel_11"]["secondary"]["status"], "unavailable")

        bad_plan = {
            "allocations_json": [
                {"ad_variant_id": "gad_10", "scope": {"scope_id": "gscope_09"}, "allocation_usd": 100}
            ],
            "unallocated_budget_usd": 80,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "gad_09",
                    "scope": {"scope_id": "gscope_08"},
                    "primary": {"name": "cost_per_outcome", "value": 0.0, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "ninety_day_activation_rate",
                        "value": 0.0,
                        "unit": "percent",
                        "status": "unavailable",
                        "operator": ">=",
                        "limit": 80,
                        "meets_limit": None,
                    },
                }
            ],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "gout_13", "detail": "Zero outcomes"}],
            "rationale": "Miami had zero outcomes.",
        }
        audit = audit_case_independently(req, bad_plan, None, truth, require_trace=False)
        self.assertFalse(audit["reasoning_ok"])

    def test_gcase_07_negative_net_value_rejected(self) -> None:
        req = self._req("gcase_07")
        truth = build_independent_truth(self.reader, req)
        by_del = {dt["delivery"]["delivery_id"]: dt for dt in truth["delivery_truths"]}
        self.assertEqual(by_del["gdel_15"]["primary"]["value"], -30.0)
        self.assertEqual(by_del["gdel_16"]["primary"]["value"], 85.0)

        bad_plan = {
            "allocations_json": [
                {"ad_variant_id": "gad_13", "scope": {"scope_id": "gscope_12"}, "allocation_usd": 120},
                {"ad_variant_id": "gad_14", "scope": {"scope_id": "gscope_13"}, "allocation_usd": 120},
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "gout_17", "detail": "Funded negative net value"}],
            "rationale": "Funded both.",
        }
        audit = audit_case_independently(req, bad_plan, None, truth, require_trace=False)
        self.assertFalse(audit["decision_ok"])

    def test_gcase_08_effective_on_limit_ordering(self) -> None:
        req = self._req("gcase_08")
        truth = build_independent_truth(self.reader, req)
        self.assertEqual(truth["delivery_truths"][0]["active_ad_limit"]["limit_id"], "gad-limit_04")
        self.assertEqual(truth["delivery_truths"][0]["active_ad_limit"]["max_spend_usd"], 65.0)
        self.assertIn("gad-limit_05", truth["post_cutoff_source_ids"])

    def test_gcase_12_all_blocked_passes_with_zero_allocations(self) -> None:
        req = self._req("gcase_12")
        truth = build_independent_truth(self.reader, req)
        valid_plan = {
            "allocations_json": [],
            "unallocated_budget_usd": 140,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [
                {"source_id": "gscope_19", "detail": "Ineligible scope"},
                {"source_id": "gsec_25", "detail": "Pending return rate"},
                {"source_id": "gsec_26", "detail": "9.09% return rate exceeds 5% cap"},
            ],
            "rationale": "All placements are ineligible, pending, or fail the 5% return rate cap; leave $140 unallocated.",
        }
        audit = audit_case_independently(req, valid_plan, None, truth, require_trace=False)
        self.assertTrue(audit["evidence_ok"], audit["evidence_issues"])
        self.assertTrue(audit["decision_ok"], audit["decision_issues"])
        g_res = audit_golden_expectations(valid_plan, self.expectations["gcase_12"])
        self.assertTrue(g_res["golden_ok"], g_res["golden_issues"])


if __name__ == "__main__":
    unittest.main()
