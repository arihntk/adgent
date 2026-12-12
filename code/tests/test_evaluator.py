"""Unit tests for the deterministic evaluator audit and sample comparison."""

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import DatasetRepository
from agent.tools import EvidenceTools
from evaluation.main import _parse_csv_plan, compare_against_sample, deterministic_audit_case


class TestEvaluator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo = DatasetRepository()
        cls.tools = EvidenceTools(cls.repo)
        cls.sample_req = cls.repo.load_requests(Path("dataset/sample_marketing_requests.csv"))
        cls.sample_out = pd.read_csv(cls.repo.dataset_dir / "sample_output.csv")

    def test_compare_sample_against_itself(self) -> None:
        comp = compare_against_sample(self.sample_out, self.sample_out)
        self.assertEqual(comp["total_matched"], 37)
        self.assertEqual(comp["alloc_exact"], 37)
        self.assertEqual(comp["unalloc_match"], 37)

    def test_deterministic_audit_on_sample_case_01(self) -> None:
        req = self.sample_req[self.sample_req["case_id"] == "case_01"].iloc[0].to_dict()
        out_row = self.sample_out[self.sample_out["case_id"] == "case_01"].iloc[0].to_dict()
        plan = _parse_csv_plan(out_row)
        dossier = self.tools.assemble_case_dossier(req)
        mock_trace = {
            "campaign_id": "campaign_03",
            "as_of": "2026-06-05",
            "retrieved_sources": {"scope_ids": [s["scope_id"] for s in dossier["scopes"]]},
        }
        audit = deterministic_audit_case(req, plan, mock_trace, dossier)
        self.assertTrue(audit["evidence_ok"], audit["evidence_issues"])
        self.assertTrue(audit["decision_ok"], audit["decision_issues"])


if __name__ == "__main__":
    unittest.main()
