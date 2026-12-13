"""Unit tests for the deterministic plan verifier and CSV formatting."""

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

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

    def test_catches_proposed_test_math_and_deadline_errors(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        bad = self._valid_sample_case_01()
        bad["comparisons_json"].append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A", "B"],
                "varied": ["opening"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if lower CPO.",
                "estimated_cost_usd": 100.0,
                "available_for_test_usd": 180.0,
                "fits_budget": True,
                "start_date": "2026-07-21",
                "delivery_days": 4,
                "reporting_window_days": 7,
                "result_deadline": "2026-07-28",
                "fits_deadline": True,
            }
        )
        ok, errs = verify_plan(bad, dossier)
        self.assertFalse(ok)
        self.assertTrue(any("available_for_test_usd" in e for e in errs))
        self.assertTrue(any("fits_deadline" in e for e in errs))

    def test_catches_omitted_ab_test_and_projected_status_mismatch(self) -> None:
        row = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        dossier = self.tools.assemble_case_dossier(row)
        bad = self._valid_sample_case_01()
        bad["comparisons_json"] = []
        bad["decision_metrics_json"][0]["primary"]["value"] = 25.0
        ok, errs = verify_plan(bad, dossier)
        self.assertFalse(ok)
        self.assertTrue(any("Completed A/B test" in e for e in errs))
        self.assertTrue(any("primary.value=25.0" in e for e in errs))

    def test_catches_pending_primary_and_indivisible_block(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))
        r58 = full_df[full_df["case_id"] == "case_58"].iloc[0].to_dict()
        d58 = self.tools.assemble_case_dossier(r58)
        bad58 = {
            "allocations_json": [
                {"ad_variant_id": "ad_184", "scope": {"scope_id": "scope_241"}, "allocation_usd": 120}
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_58",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["caption"],
                    "held_fixed": ["audience"],
                    "finding": "Pending reconciliation.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_58", "detail": "test"}],
            "rationale": "Funded pending primary.",
        }
        ok58, errs58 = verify_plan(bad58, d58)
        self.assertFalse(ok58)
        self.assertTrue(any("pending/unavailable primary outcome" in e for e in errs58))

        r54 = full_df[full_df["case_id"] == "case_54"].iloc[0].to_dict()
        d54 = self.tools.assemble_case_dossier(r54)
        bad54 = {
            "allocations_json": [
                {"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_336"}, "allocation_usd": 100}
            ],
            "unallocated_budget_usd": 60,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_54", "detail": "test"}],
            "rationale": "Partial block.",
        }
        ok54, errs54 = verify_plan(bad54, d54)
        self.assertFalse(ok54)
        self.assertTrue(any("indivisible block price" in e for e in errs54))

    def test_catches_pooled_secondary_violation_case_161(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))
        r161 = full_df[full_df["case_id"] == "case_161"].iloc[0].to_dict()
        d161 = self.tools.assemble_case_dossier(r161)
        bad = {
            "allocations_json": [
                {"ad_variant_id": "ad_173", "scope": {"scope_id": "scope_208"}, "allocation_usd": 125}
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_161",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["copy"],
                    "held_fixed": ["audience"],
                    "finding": "Pooled return rate is 10.46%.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_161", "detail": "test"}],
            "rationale": "Funded ad_173 despite pooled return failure.",
        }
        ok, errs = verify_plan(bad, d161)
        self.assertFalse(ok)
        self.assertTrue(any("pooled secondary rate" in e for e in errs))

    def test_catches_negative_projected_net_value_and_full_booking(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))
        r470 = full_df[full_df["case_id"] == "case_470"].iloc[0].to_dict()
        d470 = self.tools.assemble_case_dossier(r470)
        bad470 = {
            "allocations_json": [
                {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_564"}, "allocation_usd": 135}
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_470", "detail": "test"}],
            "rationale": "Funded unprofitable reservation.",
        }
        ok470, errs470 = verify_plan(bad470, d470)
        self.assertFalse(ok470)
        self.assertTrue(any("projected net_value" in e for e in errs470))

        r59 = full_df[full_df["case_id"] == "case_59"].iloc[0].to_dict()
        d59 = self.tools.assemble_case_dossier(r59)
        partial59 = {
            "allocations_json": [
                {"ad_variant_id": "ad_101", "scope": {"scope_id": "scope_340"}, "allocation_usd": 100}
            ],
            "unallocated_budget_usd": 35,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_59", "detail": "test"}],
            "rationale": "Partial reservation.",
        }
        ok59, errs59 = verify_plan(partial59, d59)
        self.assertFalse(ok59)
        self.assertTrue(any("indivisible block price" in e for e in errs59))

    def test_uncertainty_cohort_case_642_passes_and_case_643_blocked(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))
        r642 = full_df[full_df["case_id"] == "case_642"].iloc[0].to_dict()
        d642 = self.tools.assemble_case_dossier(r642)
        plan642 = {
            "allocations_json": [
                {"ad_variant_id": "ad_191", "scope": {"scope_id": "scope_1462"}, "allocation_usd": 140}
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_642",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["Spanish copy"],
                    "held_fixed": ["video"],
                    "finding": "Worst-case 2.0% <= 2%.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_642", "detail": "worst-case 2%"}],
            "rationale": "Worst-case 2% meets 2% cap.",
        }
        ok642, errs642 = verify_plan(plan642, d642)
        self.assertTrue(ok642, errs642)

        r643 = full_df[full_df["case_id"] == "case_643"].iloc[0].to_dict()
        d643 = self.tools.assemble_case_dossier(r643)
        bad643 = json.loads(json.dumps(plan642))
        bad643["allocations_json"][0]["scope"]["scope_id"] = "scope_1464"
        bad643["comparisons_json"][0]["comparison_id"] = "ab-test_643"
        bad643["evidence_refs_json"][0]["source_id"] = "case_643"
        ok643, errs643 = verify_plan(bad643, d643)
        self.assertFalse(ok643)
        self.assertTrue(any("worst-case cohort rate" in e for e in errs643))

    def test_catches_pending_primary_confirmed_and_tool_deadline_mismatch(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))
        r58 = full_df[full_df["case_id"] == "case_58"].iloc[0].to_dict()
        d58 = self.tools.assemble_case_dossier(r58)
        bad58 = {
            "allocations_json": [],
            "unallocated_budget_usd": 120,
            "decision_metrics_json": [
                {
                    "ad_variant_id": "ad_184",
                    "scope": {"scope_id": "scope_241"},
                    "primary": {"name": "cost_per_outcome", "value": 9.48, "unit": "USD", "status": "confirmed"},
                    "secondary": {
                        "name": "first_sandbox_publish_failure_rate",
                        "value": 8.77,
                        "unit": "percent",
                        "status": "confirmed",
                        "operator": "<=",
                        "limit": 10.0,
                        "meets_limit": True,
                    },
                }
            ],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_58",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["copy"],
                    "held_fixed": ["audience"],
                    "finding": "Pending.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_58", "detail": "test"}],
            "rationale": "Pending primary.",
        }
        ok58, errs58 = verify_plan(bad58, d58)
        self.assertFalse(ok58)
        self.assertTrue(any("marks pooled primary status='confirmed'" in e for e in errs58))

        row01 = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        d01 = self.tools.assemble_case_dossier(row01)
        bad_dl = self._valid_sample_case_01()
        bad_dl["comparisons_json"].append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A", "B"],
                "varied": ["opening"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if lower CPO.",
                "estimated_cost_usd": 160,
                "available_for_test_usd": 15,
                "fits_budget": False,
                "fits_deadline": True,
            }
        )
        tool_calls = [
            {
                "tool": "compute_test_feasibility_and_math",
                "args": {},
                "result": {
                    "estimated_cost_usd": 160.0,
                    "fits_budget": False,
                    "fits_deadline": False,
                    "result_date": "2026-08-01",
                    "result_deadline": "2026-07-28",
                },
            }
        ]
        ok_dl, errs_dl = verify_plan(bad_dl, d01, tool_calls=tool_calls)
        self.assertFalse(ok_dl)
        self.assertTrue(any("computed tool result fits_deadline=False" in e for e in errs_dl))

    def test_catches_missing_available_for_test_and_unfunded_compliant_placement(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))

        # 1. Proposed comparison with estimated_cost_usd must include available_for_test_usd and fits_budget,
        # and multi-call tool results agreeing on fits_deadline must still be enforced.
        row01 = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        d01 = self.tools.assemble_case_dossier(row01)
        bad_prop = self._valid_sample_case_01()
        bad_prop["comparisons_json"].append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A", "B"],
                "varied": ["opening"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if lower CPO.",
                "estimated_cost_usd": 160.0,
                "fits_budget": True,
                "fits_deadline": True,
            }
        )
        multi_tool_calls = [
            {
                "tool": "compute_test_feasibility_and_math",
                "args": {"available_for_test_usd": 15},
                "result": {"estimated_cost_usd": 160.0, "fits_budget": False, "fits_deadline": False},
            },
            {
                "tool": "compute_test_feasibility_and_math",
                "args": {"available_for_test_usd": 160},
                "result": {"estimated_cost_usd": 160.0, "fits_budget": True, "fits_deadline": False},
            },
        ]
        ok_p, errs_p = verify_plan(bad_prop, d01, tool_calls=multi_tool_calls)
        self.assertFalse(ok_p)
        self.assertTrue(any("must include available_for_test_usd" in e for e in errs_p))
        self.assertTrue(any("fits_budget=True contradicts" in e for e in errs_p))
        self.assertTrue(any("computed tool result fits_deadline=False" in e for e in errs_p))

        # 2. Under cost_per_outcome, leaving an eligible compliant placement unfunded is rejected
        r91 = full_df[full_df["case_id"] == "case_91"].iloc[0].to_dict()
        d91 = self.tools.assemble_case_dossier(r91)
        empty91 = {
            "allocations_json": [],
            "unallocated_budget_usd": 174,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_91", "detail": "test"}],
            "rationale": "Left all compliant placements unfunded.",
        }
        ok91, errs91 = verify_plan(empty91, d91)
        self.assertFalse(ok91)
        self.assertTrue(any("unused fundable capacity" in e for e in errs91))

        # 3. Creative-locked zero-allocation case (case_639) is NOT falsely rejected
        r639 = full_df[full_df["case_id"] == "case_639"].iloc[0].to_dict()
        d639 = self.tools.assemble_case_dossier(r639)
        empty639 = {
            "allocations_json": [],
            "unallocated_budget_usd": 150,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [
                {
                    "status": "analyzed",
                    "comparison_id": "ab-test_639",
                    "arms": ["arm_01", "arm_02"],
                    "varied": ["copy"],
                    "held_fixed": ["image"],
                    "finding": "Image shows wrong address and cropping is locked.",
                }
            ],
            "evidence_refs_json": [{"source_id": "case_639", "detail": "production locked"}],
            "rationale": "Cannot crop storefront image; leave $150 unallocated.",
        }
        ok639, errs639 = verify_plan(empty639, d639)
        self.assertTrue(ok639, errs639)

    def test_extra_metric_trap_suboptimal_cpo_omitted_cost_and_single_block(self) -> None:
        full_df = self.repo.load_requests(Path("dataset/marketing_requests.csv"))

        # 1. case_76 has two secondary metrics; cheaper ad_21 fails >=88%, pricier ad_23 passes.
        # Leaving ad_23 unfunded must be rejected; case_429 where both fail must pass with [].
        r76 = full_df[full_df["case_id"] == "case_76"].iloc[0].to_dict()
        d76 = self.tools.assemble_case_dossier(r76)
        empty76 = {
            "allocations_json": [],
            "unallocated_budget_usd": 135,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_76", "detail": "test"}],
            "rationale": "Left pricier compliant ad_23 unfunded.",
        }
        ok76, errs76 = verify_plan(empty76, d76)
        self.assertFalse(ok76)
        self.assertTrue(any("unused fundable capacity" in e for e in errs76))

        r429 = full_df[full_df["case_id"] == "case_429"].iloc[0].to_dict()
        d429 = self.tools.assemble_case_dossier(r429)
        empty429 = {
            "allocations_json": [],
            "unallocated_budget_usd": 140,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_429", "detail": "both fail 94%"}],
            "rationale": "Both ads fail the 94% first-attempt floor.",
        }
        ok429, errs429 = verify_plan(empty429, d429)
        self.assertTrue(ok429, errs429)

        # 2. Suboptimal cost_per_outcome allocation (case_01: funding $9/order ad_12 $70? wait scope_110 has cap=55 for ad_12,
        # so use case_06: funding costlier scope_104 $95 and cheaper scope_02 $65 when scope_02 cap=74)
        r06 = self.sample_df[self.sample_df["case_id"] == "case_06"].iloc[0].to_dict()
        d06 = self.tools.assemble_case_dossier(r06)
        subopt06 = {
            "allocations_json": [
                {"ad_variant_id": "ad_27", "scope": {"scope_id": "scope_02"}, "allocation_usd": 65},
                {"ad_variant_id": "ad_27", "scope": {"scope_id": "scope_104"}, "allocation_usd": 95},
            ],
            "unallocated_budget_usd": 0,
            "decision_metrics_json": [],
            "creative_recommendations_json": [],
            "comparisons_json": [],
            "evidence_refs_json": [{"source_id": "case_06", "detail": "test"}],
            "rationale": "Suboptimal allocation.",
        }
        ok06, errs06 = verify_plan(subopt06, d06)
        self.assertFalse(ok06)
        self.assertTrue(any("Suboptimal cost_per_outcome" in e for e in errs06))

        # 3. Proposed comparison omitting estimated_cost_usd after tool computed it is rejected
        row01 = self.sample_df[self.sample_df["case_id"] == "case_01"].iloc[0].to_dict()
        d01 = self.tools.assemble_case_dossier(row01)
        omitted_cost = self._valid_sample_case_01()
        omitted_cost["comparisons_json"].append(
            {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["A", "B"],
                "varied": ["opening"],
                "held_fixed": ["audience"],
                "decision_rule": "Switch if lower CPO.",
                "fits_deadline": False,
            }
        )
        tcalls = [
            {
                "tool": "compute_test_feasibility_and_math",
                "args": {"arm_cost_usd": 70, "setup_fee_usd": 20},
                "result": {"estimated_cost_usd": 160.0, "fits_deadline": False},
            }
        ]
        ok_oc, errs_oc = verify_plan(omitted_cost, d01, tool_calls=tcalls)
        self.assertFalse(ok_oc)
        self.assertTrue(any("must include estimated_cost_usd=160.0" in e for e in errs_oc))

        # 4. Placement approval creative gate (case_61) and single-block check (case_54)
        r61 = full_df[full_df["case_id"] == "case_61"].iloc[0].to_dict()
        d61 = self.tools.assemble_case_dossier(r61)
        from agent.verifier import _has_creative_or_extra_gate, _is_single_block_question
        self.assertTrue(_has_creative_or_extra_gate(d61))

        r54 = full_df[full_df["case_id"] == "case_54"].iloc[0].to_dict()
        self.assertTrue(_is_single_block_question(str(r54["question"]).lower(), True))

    def test_all_37_sample_output_plans_pass_verifier(self) -> None:
        sample_out = pd.read_csv("dataset/sample_output.csv").set_index("case_id", drop=False).to_dict("index")
        for _, r in self.sample_df.iterrows():
            cid = r["case_id"]
            gt = sample_out[cid]
            plan = {
                "allocations_json": json.loads(gt["allocations_json"]),
                "unallocated_budget_usd": float(gt["unallocated_budget_usd"]),
                "decision_metrics_json": json.loads(gt["decision_metrics_json"]),
                "creative_recommendations_json": json.loads(gt["creative_recommendations_json"]),
                "comparisons_json": json.loads(gt["comparisons_json"]),
                "evidence_refs_json": json.loads(gt["evidence_refs_json"]),
                "rationale": str(gt["rationale"]),
            }
            dossier = self.tools.assemble_case_dossier(r.to_dict())
            ok, errs = verify_plan(plan, dossier)
            self.assertTrue(ok, f"Sample {cid} failed verify_plan: {errs}")


if __name__ == "__main__":
    unittest.main()
