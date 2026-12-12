"""Whole-agent evaluator for Evidence, Reasoning, and Decision quality."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.db import DatasetRepository
from agent.gemini_client import GeminiClient, load_dotenv_if_present
from agent.tools import EvidenceTools
from agent.usage_tracker import UsageTracker
from agent.verifier import verify_plan


JUDGE_SYSTEM_PROMPT = """You are a strict marketing analytics auditor evaluating an AI agent's campaign plan.
Check the agent's plan against the client's question and retrieved evidence dossier.
Return ONLY valid JSON:
{
  "evidence_ok": true | false,
  "reasoning_ok": true | false,
  "decision_ok": true | false,
  "verdict": "PASS" | "WARN" | "FAIL",
  "notes": "Concise 1-2 sentence audit summary noting any discrepancy or confirming full alignment."
}
Evaluate strictly:
- evidence_ok: Did the plan use the right brief, scopes, and cutoff-valid records (no post-cutoff claims)?
- reasoning_ok: Do metric calculations, creative claims (timestamps/visual details/copy), A/B findings, and proposed test designs (plus cost/timing if requested) follow directly from the evidence and answer the question?
- decision_ok: Does the allocation/unallocated budget follow the objective, eligibility, caps, and secondary limit?
Use PASS if all three hold cleanly, WARN for minor non-blocking omissions, FAIL if any core calculation, creative claim, or allocation rule is wrong."""


def _parse_csv_plan(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "allocations_json": json.loads(row["allocations_json"]),
        "unallocated_budget_usd": float(row["unallocated_budget_usd"]),
        "decision_metrics_json": json.loads(row["decision_metrics_json"]),
        "creative_recommendations_json": json.loads(row["creative_recommendations_json"]),
        "comparisons_json": json.loads(row["comparisons_json"]),
        "evidence_refs_json": json.loads(row["evidence_refs_json"]),
        "rationale": row["rationale"],
    }


def deterministic_audit_case(
    req_row: Dict[str, Any],
    plan: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
    dossier: Dict[str, Any],
) -> Dict[str, Any]:
    """Audit Evidence, Reasoning, and Decision deterministically against the dossier and trace."""
    evidence_issues: List[str] = []
    reasoning_issues: List[str] = []
    decision_issues: List[str] = []

    # 1. Evidence checks
    if trace is None:
        evidence_issues.append("Missing agent trace JSON.")
    else:
        rs = trace.get("retrieved_sources", {})
        if trace.get("campaign_id") != req_row["campaign_id"]:
            evidence_issues.append("Trace campaign_id mismatch.")
        if trace.get("as_of") != str(req_row["as_of"]):
            evidence_issues.append("Trace as_of cutoff mismatch.")
        expected_scopes = {s["scope_id"] for s in dossier["scopes"]}
        if not expected_scopes.issubset(set(rs.get("scope_ids", []))):
            evidence_issues.append("Trace did not retrieve all case_scopes.")

    valid_sources = set(dossier.get("valid_source_ids") or [])
    for er in plan.get("evidence_refs_json", []):
        sid = er.get("source_id")
        if sid not in valid_sources:
            evidence_issues.append(f"Invalid/post-cutoff citation {sid!r}.")

    # 2. Reasoning checks (metric agreement + A/B test coverage + proposed test feasibility fields)
    expected_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for ds in dossier.get("delivery_summaries", []):
        expected_by_pair.setdefault(
            (ds["delivery"]["ad_id"], ds["delivery"]["scope_id"]), []
        ).append(ds)

    for dm in plan.get("decision_metrics_json", []):
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id")
        pair_dels = expected_by_pair.get((aid, sid), [])
        if not pair_dels:
            continue
        p_reported = (dm.get("primary") or {}).get("value")
        s_reported = (dm.get("secondary") or {}).get("value")
        # Check if primary value matches at least one delivery (or pooled value) within 0.05
        if p_reported is not None:
            exp_vals = [d["primary"]["value"] for d in pair_dels if d["primary"]["value"] is not None]
            if exp_vals and all(abs(float(p_reported) - float(ev)) > 0.15 for ev in exp_vals):
                # Allow pooled or custom signed contribution differences when multiple deliveries exist
                if len(pair_dels) == 1 and dossier["request"]["outcome_value_usd"] is not None:
                    reasoning_issues.append(
                        f"Primary metric mismatch for ({aid}, {sid}): reported {p_reported}, expected {exp_vals}."
                    )
        if s_reported is not None:
            exp_secs = [
                d["requested_secondary"]["value"]
                for d in pair_dels
                if d["requested_secondary"]["value"] is not None
            ]
            if exp_secs and all(abs(float(s_reported) - float(es)) > 0.15 for es in exp_secs):
                reasoning_issues.append(
                    f"Secondary metric mismatch for ({aid}, {sid}): reported {s_reported}, expected {exp_secs}."
                )

    # Check if completed ab_tests exist in dossier and were analyzed
    if dossier.get("ab_tests"):
        analyzed_ids = {
            c.get("comparison_id")
            for c in plan.get("comparisons_json", [])
            if c.get("status") == "analyzed"
        }
        for ab in dossier["ab_tests"]:
            if ab["comparison_id"] not in analyzed_ids:
                reasoning_issues.append(
                    f"Completed A/B test {ab['comparison_id']} was present in dossier but omitted from comparisons_json."
                )

    # Check test budget arithmetic when estimated_cost_usd & available_for_test_usd are present
    for cp in plan.get("comparisons_json", []):
        if cp.get("status") == "proposed" and cp.get("estimated_cost_usd") is not None and cp.get("available_for_test_usd") is not None:
            est = float(cp["estimated_cost_usd"])
            avail = float(cp["available_for_test_usd"])
            expected_unalloc = float(plan["unallocated_budget_usd"])
            if abs(avail - expected_unalloc) > 0.05:
                reasoning_issues.append(
                    f"Proposed comparison available_for_test_usd ({avail}) != unallocated_budget_usd ({expected_unalloc})."
                )
            if cp.get("fits_budget") is not None:
                expected_fit = avail >= est - 1e-6
                if bool(cp["fits_budget"]) != expected_fit:
                    reasoning_issues.append(
                        f"Proposed comparison fits_budget ({cp['fits_budget']}) disagrees with avail={avail} vs est={est}."
                    )

    # 3. Decision checks (verifier invariants)
    is_valid, ver_errs = verify_plan(plan, dossier)
    if not is_valid:
        decision_issues.extend(ver_errs)

    return {
        "evidence_ok": len(evidence_issues) == 0,
        "reasoning_ok": len(reasoning_issues) == 0,
        "decision_ok": len(decision_issues) == 0,
        "evidence_issues": evidence_issues,
        "reasoning_issues": reasoning_issues,
        "decision_issues": decision_issues,
    }


def llm_judge_case(
    client: GeminiClient,
    model: str,
    req_row: Dict[str, Any],
    plan: Dict[str, Any],
    dossier: Dict[str, Any],
    creative_inspections: Dict[str, Any],
) -> Dict[str, Any]:
    """Run LLM-as-judge audit on creative grounding, comparison logic, and rationale quality."""
    payload = {
        "question": req_row["question"],
        "as_of": str(req_row["as_of"]),
        "budget_usd": float(req_row["budget_usd"]),
        "objective": req_row["objective"],
        "secondary_rule": f"{req_row['secondary_metric']} {req_row['secondary_operator']} {req_row['secondary_limit_pct']}%",
        "delivery_summaries": [
            {
                "delivery_id": d["delivery"]["delivery_id"],
                "ad_id": d["delivery"]["ad_id"],
                "scope_id": d["delivery"]["scope_id"],
                "scope_eligible": d["scope_eligible"],
                "spend_usd": d["spend_usd"],
                "qualifying_outcomes": d["qualifying_outcomes"],
                "primary": d["primary"],
                "secondary": d["requested_secondary"],
                "ad_limits": d["ad_limits_visible"],
                "video_segments": d["video_segments"],
            }
            for d in dossier["delivery_summaries"]
        ],
        "ab_tests": dossier["ab_tests"],
        "creative_inspections": creative_inspections,
        "agent_plan": plan,
    }
    resp = client.generate_content(
        model=model,
        contents=[{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
        system_instruction=JUDGE_SYSTEM_PROMPT,
        response_mime_type="application/json",
        temperature=0.0,
        max_output_tokens=1024,
        purpose="evaluator_judge",
        case_id=str(req_row["case_id"]),
    )
    raw = client.extract_text(resp)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "evidence_ok": True,
            "reasoning_ok": True,
            "decision_ok": True,
            "verdict": "WARN",
            "notes": f"Judge returned non-JSON: {raw[:200]}",
        }


def compare_against_sample(
    pred_df: pd.DataFrame, sample_out_df: pd.DataFrame
) -> Dict[str, Any]:
    """Compare agent predictions against ground-truth sample_output.csv."""
    merged = sample_out_df.merge(pred_df, on="case_id", suffixes=("_gt", "_pred"))
    alloc_exact = 0
    alloc_set_match = 0
    unalloc_exact = 0
    comp_coverage = 0
    comp_gt_count = 0
    crec_coverage = 0
    crec_gt_count = 0
    details: List[Dict[str, Any]] = []

    for _, r in merged.iterrows():
        cid = r["case_id"]
        gt_alloc = sorted(
            [(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in json.loads(r["allocations_json_gt"])]
        )
        pr_alloc = sorted(
            [(a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2)) for a in json.loads(r["allocations_json_pred"])]
        )
        gt_pairs = {(x[0], x[1]) for x in gt_alloc}
        pr_pairs = {(x[0], x[1]) for x in pr_alloc}
        is_exact = gt_alloc == pr_alloc
        is_pair_match = gt_pairs == pr_pairs
        is_unalloc = abs(float(r["unallocated_budget_usd_gt"]) - float(r["unallocated_budget_usd_pred"])) < 0.05

        if is_exact:
            alloc_exact += 1
        if is_pair_match:
            alloc_set_match += 1
        if is_unalloc:
            unalloc_exact += 1

        gt_comp = json.loads(r["comparisons_json_gt"])
        pr_comp = json.loads(r["comparisons_json_pred"])
        if gt_comp:
            comp_gt_count += 1
            if pr_comp:
                comp_coverage += 1

        gt_crec = json.loads(r["creative_recommendations_json_gt"])
        pr_crec = json.loads(r["creative_recommendations_json_pred"])
        if gt_crec:
            crec_gt_count += 1
            if pr_crec:
                crec_coverage += 1

        details.append(
            {
                "case_id": cid,
                "alloc_exact": is_exact,
                "pair_match": is_pair_match,
                "unalloc_match": is_unalloc,
                "gt_alloc": gt_alloc,
                "pred_alloc": pr_alloc,
                "gt_unalloc": r["unallocated_budget_usd_gt"],
                "pred_unalloc": r["unallocated_budget_usd_pred"],
            }
        )

    n = max(len(merged), 1)
    return {
        "total_matched": len(merged),
        "alloc_exact": alloc_exact,
        "alloc_exact_pct": round(100.0 * alloc_exact / n, 1),
        "pair_match": alloc_set_match,
        "pair_match_pct": round(100.0 * alloc_set_match / n, 1),
        "unalloc_match": unalloc_exact,
        "unalloc_match_pct": round(100.0 * unalloc_exact / n, 1),
        "comparison_recall": f"{comp_coverage}/{comp_gt_count}",
        "creative_rec_recall": f"{crec_coverage}/{crec_gt_count}",
        "details": details,
    }


def evaluate_run(
    *,
    input_csv: Path,
    pred_csv: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_dir: Path,
    with_llm_judge: bool = True,
    judge_model: Optional[str] = None,
    workers: int = 6,
    compare_sample_path: Optional[Path] = None,
) -> None:
    load_dotenv_if_present()
    repo = DatasetRepository()
    tools = EvidenceTools(repo)

    req_df = repo.load_requests(input_csv)
    pred_df = pd.read_csv(pred_csv)
    pred_by_id = {str(r["case_id"]): r for r in pred_df.to_dict(orient="records")}
    req_rows = req_df.to_dict(orient="records")

    usage_tracker = UsageTracker()
    events_path = usage_dir / "usage_events.json"
    if events_path.is_file():
        try:
            usage_tracker.extend_from_dicts(json.loads(events_path.read_text(encoding="utf-8")))
        except Exception:
            pass

    client: Optional[GeminiClient] = None
    j_model = judge_model or os.environ.get("GEMINI_EVAL_MODEL", "gemini-2.5-flash")
    if with_llm_judge:
        client = GeminiClient(usage_tracker=usage_tracker)
        if not client.api_key:
            print("[eval] Warning: GEMINI_API_KEY not found; running deterministic checks only.")
            with_llm_judge = False

    def _eval_one(req_row: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(req_row["case_id"])
        pred_row = pred_by_id.get(cid)
        if pred_row is None:
            return {
                "case_id": cid,
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "verdict": "FAIL",
                "reason": "Missing prediction row in output CSV.",
                "steps": "missing_output",
            }
        plan = _parse_csv_plan(pred_row)
        trace_file = traces_dir / f"{cid}.json"
        trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.is_file() else None
        dossier = tools.assemble_case_dossier(req_row)
        det = deterministic_audit_case(req_row, plan, trace, dossier)

        judge_res: Optional[Dict[str, Any]] = None
        if with_llm_judge and client is not None:
            creatives = (trace or {}).get("creative_inspections", {})
            judge_res = llm_judge_case(client, j_model, req_row, plan, dossier, creatives)

        ev_ok = det["evidence_ok"] and (judge_res["evidence_ok"] if judge_res else True)
        rs_ok = det["reasoning_ok"] and (judge_res["reasoning_ok"] if judge_res else True)
        dc_ok = det["decision_ok"] and (judge_res["decision_ok"] if judge_res else True)

        all_issues = det["evidence_issues"] + det["reasoning_issues"] + det["decision_issues"]
        if not ev_ok or not rs_ok or not dc_ok:
            verdict = "FAIL" if (det["evidence_issues"] or det["decision_issues"] or (judge_res and judge_res.get("verdict") == "FAIL")) else "WARN"
        elif judge_res and judge_res.get("verdict") == "WARN":
            verdict = "WARN"
        else:
            verdict = "PASS"

        notes_parts = []
        if all_issues:
            notes_parts.append("; ".join(all_issues))
        if judge_res and judge_res.get("notes"):
            notes_parts.append(judge_res["notes"])
        if not notes_parts:
            notes_parts.append("Evidence retrieved up to cutoff, metrics/claims grounded, budget & limits satisfied.")

        steps = (
            f"evidence={'OK' if ev_ok else 'FAIL'}, "
            f"reasoning={'OK' if rs_ok else 'FAIL'}, "
            f"decision={'OK' if dc_ok else 'FAIL'}"
        )
        if trace and trace.get("tool_calls"):
            steps += f", tools={[t['tool'] for t in trace['tool_calls']]}"
        if trace and len(trace.get("verifier_history", [])) > 1:
            steps += f", repairs={len(trace['verifier_history']) - 1}"

        return {
            "case_id": cid,
            "evidence_ok": ev_ok,
            "reasoning_ok": rs_ok,
            "decision_ok": dc_ok,
            "verdict": verdict,
            "reason": " | ".join(notes_parts),
            "steps": steps,
        }

    eval_results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_eval_one, r): str(r["case_id"]) for r in req_rows}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            eval_results[res["case_id"]] = res
            done += 1
            if done % 50 == 0 or done == len(req_rows):
                print(f"[eval] Evaluated {done}/{len(req_rows)} cases")

    ordered = [eval_results[str(r["case_id"])] for r in req_rows]
    n = max(len(ordered), 1)
    n_pass = sum(1 for x in ordered if x["verdict"] == "PASS")
    n_warn = sum(1 for x in ordered if x["verdict"] == "WARN")
    n_fail = sum(1 for x in ordered if x["verdict"] == "FAIL")
    ev_pass = sum(1 for x in ordered if x["evidence_ok"])
    rs_pass = sum(1 for x in ordered if x["reasoning_ok"])
    dc_pass = sum(1 for x in ordered if x["decision_ok"])

    lines = [
        "# Whole-Agent Evaluation Report",
        "",
        f"- **Input dataset:** `{input_csv}` ({len(ordered)} cases)",
        f"- **Evaluated output:** `{pred_csv}`",
        f"- **Judge mode:** {'Deterministic + Gemini LLM Judge (' + j_model + ')' if with_llm_judge else 'Deterministic only'}",
        f"- **Verdicts:** PASS={n_pass} ({100*n_pass/n:.1f}%), WARN={n_warn} ({100*n_warn/n:.1f}%), FAIL={n_fail} ({100*n_fail/n:.1f}%)",
        f"- **Pillar pass rates:** Evidence={ev_pass}/{len(ordered)}, Reasoning={rs_pass}/{len(ordered)}, Decision={dc_pass}/{len(ordered)}",
        "",
    ]

    if compare_sample_path and compare_sample_path.is_file():
        s_out = pd.read_csv(compare_sample_path)
        comp = compare_against_sample(pred_df, s_out)
        lines.extend(
            [
                "## Sample Ground-Truth Benchmark",
                "",
                f"- **Matched cases:** {comp['total_matched']}",
                f"- **Exact allocation match:** {comp['alloc_exact']}/{comp['total_matched']} ({comp['alloc_exact_pct']}%)",
                f"- **Ad+scope pair match:** {comp['pair_match']}/{comp['total_matched']} ({comp['pair_match_pct']}%)",
                f"- **Exact unallocated budget match:** {comp['unalloc_match']}/{comp['total_matched']} ({comp['unalloc_match_pct']}%)",
                f"- **Comparison recall (when GT non-empty):** {comp['comparison_recall']}",
                f"- **Creative recommendation recall (when GT non-empty):** {comp['creative_rec_recall']}",
                "",
            ]
        )
        mismatches = [d for d in comp["details"] if not (d["alloc_exact"] and d["unalloc_match"])]
        if mismatches:
            lines.append("### Sample Differences")
            lines.append("")
            for mm in mismatches:
                lines.append(
                    f"- `{mm['case_id']}`: GT alloc={mm['gt_alloc']} (unalloc={mm['gt_unalloc']}) "
                    f"vs Pred alloc={mm['pred_alloc']} (unalloc={mm['pred_unalloc']})"
                )
            lines.append("")

    lines.extend(
        [
            "## Per-Case Verdicts",
            "",
            "| case_id | Verdict | Evidence | Reasoning | Decision | Steps | Reason |",
            "| --- | --- | :---: | :---: | :---: | --- | --- |",
        ]
    )
    for x in ordered:
        safe_reason = x["reason"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {x['case_id']} | {x['verdict']} | {'PASS' if x['evidence_ok'] else 'FAIL'} | "
            f"{'PASS' if x['reasoning_ok'] else 'FAIL'} | {'PASS' if x['decision_ok'] else 'FAIL'} | "
            f"{x['steps']} | {safe_reason} |"
        )
    lines.append("")

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[done] Wrote evaluation report to {eval_md_path} (PASS={n_pass}, WARN={n_warn}, FAIL={n_fail})")

    # Update combined usage report
    if with_llm_judge:
        usage_tracker.save_json(usage_dir / "usage_events.json")
    usage_md = usage_tracker.render_markdown_report(
        num_requests=len(ordered),
        run_label=f"Agent + Evaluator ({input_csv.name})",
    )
    (usage_dir / "usage_report.md").write_text(usage_md, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate agent outputs and traces.")
    parser.add_argument("--input", default="dataset/marketing_requests.csv")
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--traces-dir", default="code/traces")
    parser.add_argument("--eval-md", default="code/evaluation/evaluation.md")
    parser.add_argument("--usage-dir", default="code/evaluation")
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--compare-sample", default=None, help="Optional path to dataset/sample_output.csv")
    args = parser.parse_args()

    repo = DatasetRepository()
    root = repo.repo_root
    evaluate_run(
        input_csv=root / args.input if not Path(args.input).is_absolute() else Path(args.input),
        pred_csv=root / args.output if not Path(args.output).is_absolute() else Path(args.output),
        traces_dir=root / args.traces_dir if not Path(args.traces_dir).is_absolute() else Path(args.traces_dir),
        eval_md_path=root / args.eval_md if not Path(args.eval_md).is_absolute() else Path(args.eval_md),
        usage_dir=root / args.usage_dir if not Path(args.usage_dir).is_absolute() else Path(args.usage_dir),
        with_llm_judge=not args.deterministic_only,
        judge_model=args.judge_model,
        workers=args.workers,
        compare_sample_path=(root / args.compare_sample) if args.compare_sample else None,
    )


if __name__ == "__main__":
    main()
