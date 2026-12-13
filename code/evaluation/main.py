"""Isolated whole-agent evaluator for Evidence, Reasoning, Decision, and Golden Anomalies.

Zero imports from `agent.*`. Can evaluate existing outputs or execute the
agent as a black-box subprocess against an isolated dataset directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.judge import EvalGeminiJudge, EvalUsageLog, load_eval_dotenv
from evaluation.oracle import (
    EvalDatasetReader,
    audit_case_independently,
    audit_golden_expectations,
    build_independent_truth,
    parse_plan_from_csv_row,
)


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "code").is_dir() and (parent / "dataset").is_dir():
            return parent
    raise FileNotFoundError("Could not locate repository root.")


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
            [
                (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                for a in json.loads(r["allocations_json_gt"])
            ]
        )
        pr_alloc = sorted(
            [
                (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
                for a in json.loads(r["allocations_json_pred"])
            ]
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

        if json.loads(r["comparisons_json_gt"]):
            comp_gt_count += 1
            if json.loads(r["comparisons_json_pred"]):
                comp_coverage += 1

        if json.loads(r["creative_recommendations_json_gt"]):
            crec_gt_count += 1
            if json.loads(r["creative_recommendations_json_pred"]):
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


def run_agent_blackbox(
    *,
    repo_root: Path,
    dataset_dir: Path,
    input_csv: Path,
    output_csv: Path,
    traces_dir: Path,
    usage_dir: Path,
    cache_path: Path,
    model: Optional[str] = None,
    workers: int = 4,
    refresh_creatives: bool = False,
) -> None:
    """Invoke the agent via its public CLI in an isolated subprocess (zero ground truth passed)."""
    cmd = [
        sys.executable,
        str(repo_root / "code" / "main.py"),
        "--dataset-dir",
        str(dataset_dir),
        "--input",
        str(input_csv),
        "--output",
        str(output_csv),
        "--traces-dir",
        str(traces_dir),
        "--usage-dir",
        str(usage_dir),
        "--cache-path",
        str(cache_path),
        "--workers",
        str(workers),
    ]
    if model:
        cmd.extend(["--model", model])
    if refresh_creatives:
        cmd.append("--refresh-creatives")
    print(f"[eval] Launching black-box agent subprocess: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(repo_root), check=True)


def evaluate_run(
    *,
    dataset_dir: Path,
    input_csv: Path,
    pred_csv: Path,
    traces_dir: Path,
    eval_md_path: Path,
    usage_dir: Path,
    with_llm_judge: bool = True,
    judge_model: Optional[str] = None,
    workers: int = 6,
    compare_sample_path: Optional[Path] = None,
    golden_expectations_path: Optional[Path] = None,
    require_trace: bool = True,
) -> Dict[str, Any]:
    repo_root = _find_repo_root()
    load_eval_dotenv(repo_root)

    reader = EvalDatasetReader(dataset_dir)
    req_df = reader.load_requests(input_csv)
    pred_df = pd.read_csv(pred_csv)
    pred_by_id = {str(r["case_id"]): r for r in pred_df.to_dict(orient="records")}
    req_rows = req_df.to_dict(orient="records")

    golden_map: Dict[str, Dict[str, Any]] = {}
    if golden_expectations_path and golden_expectations_path.is_file():
        golden_map = json.loads(golden_expectations_path.read_text(encoding="utf-8"))

    usage_log = EvalUsageLog()
    usage_log.extend_from_json(usage_dir / "usage_events.json")

    j_model = judge_model or os.environ.get("GEMINI_EVAL_MODEL", "gemini-2.5-flash")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    judge: Optional[EvalGeminiJudge] = None
    if with_llm_judge:
        if not api_key:
            print("[eval] Warning: GEMINI_API_KEY not found; running deterministic checks only.")
            with_llm_judge = False
        else:
            judge = EvalGeminiJudge(api_key=api_key, model=j_model, usage_log=usage_log)

    def _eval_one(req_row: Dict[str, Any]) -> Dict[str, Any]:
        cid = str(req_row["case_id"])
        pred_row = pred_by_id.get(cid)
        if pred_row is None:
            return {
                "case_id": cid,
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "golden_ok": False if cid in golden_map else None,
                "anomaly_category": golden_map.get(cid, {}).get("anomaly_category"),
                "capability": golden_map.get(cid, {}).get("capability"),
                "golden_issues": ["Missing prediction row in output CSV."] if cid in golden_map else [],
                "verdict": "FAIL",
                "reason": "Missing prediction row in output CSV.",
                "steps": "missing_output",
            }

        plan, parse_errs = parse_plan_from_csv_row(pred_row)
        if plan is None:
            return {
                "case_id": cid,
                "evidence_ok": False,
                "reasoning_ok": False,
                "decision_ok": False,
                "golden_ok": False if cid in golden_map else None,
                "anomaly_category": golden_map.get(cid, {}).get("anomaly_category"),
                "capability": golden_map.get(cid, {}).get("capability"),
                "golden_issues": ["CSV/JSON contract error: " + "; ".join(parse_errs)] if cid in golden_map else [],
                "verdict": "FAIL",
                "reason": "CSV/JSON contract error: " + "; ".join(parse_errs),
                "steps": "csv_contract=FAIL",
            }

        trace_file = traces_dir / f"{cid}.json"
        trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.is_file() else None
        truth = build_independent_truth(reader, req_row)
        det = audit_case_independently(req_row, plan, trace, truth, require_trace=require_trace)

        golden_res: Optional[Dict[str, Any]] = None
        if cid in golden_map:
            golden_res = audit_golden_expectations(plan, golden_map[cid])

        judge_res: Optional[Dict[str, Any]] = None
        if with_llm_judge and judge is not None:
            creatives = (trace or {}).get("creative_inspections", {})
            judge_res = judge.judge_case(req_row, plan, truth, creatives)

        ev_ok = det["evidence_ok"] and (judge_res["evidence_ok"] if judge_res else True)
        rs_ok = det["reasoning_ok"] and (judge_res["reasoning_ok"] if judge_res else True)
        dc_ok = det["decision_ok"] and (judge_res["decision_ok"] if judge_res else True)
        g_ok = golden_res["golden_ok"] if golden_res is not None else True

        all_issues = det["evidence_issues"] + det["reasoning_issues"] + det["decision_issues"]
        if golden_res:
            all_issues.extend(golden_res["golden_issues"])

        if not ev_ok or not rs_ok or not dc_ok or not g_ok:
            if (
                det["evidence_issues"]
                or det["decision_issues"]
                or (golden_res and not golden_res["golden_ok"])
                or (judge_res and judge_res.get("verdict") == "FAIL")
            ):
                verdict = "FAIL"
            else:
                verdict = "WARN"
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
            notes_parts.append("Independent evidence, metrics, cutoff, limits, and expectations passed.")

        steps = (
            f"evidence={'OK' if ev_ok else 'FAIL'}, "
            f"reasoning={'OK' if rs_ok else 'FAIL'}, "
            f"decision={'OK' if dc_ok else 'FAIL'}"
        )
        if golden_res is not None:
            steps += f", golden={'OK' if g_ok else 'FAIL'}"
        if trace and trace.get("tool_calls"):
            steps += f", tools={[t['tool'] for t in trace['tool_calls']]}"
        if trace and len(trace.get("verifier_history", [])) > 1:
            steps += f", repairs={len(trace['verifier_history']) - 1}"

        return {
            "case_id": cid,
            "evidence_ok": ev_ok,
            "reasoning_ok": rs_ok,
            "decision_ok": dc_ok,
            "golden_ok": golden_res["golden_ok"] if golden_res else None,
            "anomaly_category": golden_res["anomaly_category"] if golden_res else None,
            "capability": golden_res["capability"] if golden_res else None,
            "golden_issues": golden_res["golden_issues"] if golden_res else [],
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
        "# Whole-Agent Evaluation Report (Isolated Oracle)",
        "",
        f"- **Dataset directory:** `{dataset_dir}`",
        f"- **Input dataset:** `{input_csv}` ({len(ordered)} cases)",
        f"- **Evaluated output:** `{pred_csv}`",
        f"- **Judge mode:** {'Independent Oracle + Gemini LLM Judge (' + j_model + ')' if with_llm_judge else 'Independent Oracle (Deterministic only)'}",
        f"- **Verdicts:** PASS={n_pass} ({100*n_pass/n:.1f}%), WARN={n_warn} ({100*n_warn/n:.1f}%), FAIL={n_fail} ({100*n_fail/n:.1f}%)",
        f"- **Pillar pass rates:** Evidence={ev_pass}/{len(ordered)}, Reasoning={rs_pass}/{len(ordered)}, Decision={dc_pass}/{len(ordered)}",
        "",
    ]

    golden_rows = [x for x in ordered if x.get("golden_ok") is not None]
    if golden_rows:
        g_pass = sum(1 for x in golden_rows if x["golden_ok"])
        lines.extend(
            [
                "## Golden Synthetic Anomaly & Capability Scorecard",
                "",
                f"- **Golden benchmark pass rate:** {g_pass}/{len(golden_rows)} ({100*g_pass/len(golden_rows):.1f}%)",
                "",
                "| case_id | Anomaly Tested | Capability | Golden Check | Notes |",
                "| --- | --- | --- | :---: | --- |",
            ]
        )
        for gr in golden_rows:
            g_status = "PASS" if gr["golden_ok"] else "FAIL"
            g_note = "; ".join(gr.get("golden_issues") or ["All expectations & anomaly assertions satisfied."]).replace("|", "/")
            lines.append(
                f"| {gr['case_id']} | `{gr['anomaly_category']}` | {gr.get('capability', '')} | {g_status} | {g_note} |"
            )
        lines.append("")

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

    if with_llm_judge:
        usage_log.save_json(usage_dir / "usage_events.json")
    usage_md = usage_log.render_markdown_report(
        num_requests=len(ordered),
        run_label=f"Agent + Evaluator ({input_csv.name})",
    )
    (usage_dir / "usage_report.md").write_text(usage_md, encoding="utf-8")

    return {
        "total": len(ordered),
        "pass": n_pass,
        "warn": n_warn,
        "fail": n_fail,
        "golden_pass": sum(1 for x in golden_rows if x["golden_ok"]) if golden_rows else None,
        "golden_total": len(golden_rows) if golden_rows else None,
        "results": ordered,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Isolated whole-agent evaluator.")
    parser.add_argument("--golden", action="store_true", help="Evaluate against isolated synthetic golden_dataset.")
    parser.add_argument("--run-agent", action="store_true", help="Execute agent as black-box subprocess before evaluating.")
    parser.add_argument("--dataset-dir", default=None, help="Dataset directory (defaults to dataset/, or golden_dataset/inputs with --golden).")
    parser.add_argument("--input", default=None, help="Requests CSV path.")
    parser.add_argument("--output", default=None, help="Agent output CSV path.")
    parser.add_argument("--traces-dir", default=None, help="Directory containing per-case agent traces.")
    parser.add_argument("--eval-md", default=None, help="Path for evaluation markdown report.")
    parser.add_argument("--usage-dir", default=None, help="Directory for usage_events.json and usage_report.md.")
    parser.add_argument("--golden-expectations", default=None, help="Optional path to isolated golden_expectations.json.")
    parser.add_argument("--deterministic-only", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--agent-model", default=None, help="Model override when --run-agent is set.")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--compare-sample", default=None, help="Optional path to dataset/sample_output.csv")
    args = parser.parse_args()

    root = _find_repo_root()

    if args.golden:
        golden_root = root / "code" / "evaluation" / "golden_dataset"
        artifacts_root = root / "code" / "evaluation" / "golden_runs" / "latest"
        dataset_dir = Path(args.dataset_dir) if args.dataset_dir else (golden_root / "inputs")
        input_csv = Path(args.input) if args.input else (dataset_dir / "marketing_requests.csv")
        output_csv = Path(args.output) if args.output else (artifacts_root / "golden_output.csv")
        traces_dir = Path(args.traces_dir) if args.traces_dir else (artifacts_root / "traces")
        eval_md = Path(args.eval_md) if args.eval_md else (artifacts_root / "golden_evaluation.md")
        usage_dir = Path(args.usage_dir) if args.usage_dir else (artifacts_root / "usage")
        golden_exp = Path(args.golden_expectations) if args.golden_expectations else (golden_root / "ground_truth" / "golden_expectations.json")
        cache_path = artifacts_root / "creative_cache.json"
    else:
        dataset_dir = Path(args.dataset_dir) if args.dataset_dir else (root / "dataset")
        input_csv = Path(args.input) if args.input else (root / "dataset" / "marketing_requests.csv")
        output_csv = Path(args.output) if args.output else (root / "output.csv")
        traces_dir = Path(args.traces_dir) if args.traces_dir else (root / "code" / "traces")
        eval_md = Path(args.eval_md) if args.eval_md else (root / "code" / "evaluation" / "evaluation.md")
        usage_dir = Path(args.usage_dir) if args.usage_dir else (root / "code" / "evaluation")
        golden_exp = Path(args.golden_expectations) if args.golden_expectations else None
        cache_path = usage_dir / "creative_cache.json" if args.dataset_dir else (root / "code" / "cache" / "creative_inspections.json")

    def _abs(p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        return p if p.is_absolute() else (root / p)

    dataset_dir = _abs(dataset_dir)
    input_csv = _abs(input_csv)
    output_csv = _abs(output_csv)
    traces_dir = _abs(traces_dir)
    eval_md = _abs(eval_md)
    usage_dir = _abs(usage_dir)
    golden_exp = _abs(golden_exp)
    cache_path = _abs(cache_path)

    assert dataset_dir and input_csv and output_csv and traces_dir and eval_md and usage_dir and cache_path

    if args.run_agent:
        run_agent_blackbox(
            repo_root=root,
            dataset_dir=dataset_dir,
            input_csv=input_csv,
            output_csv=output_csv,
            traces_dir=traces_dir,
            usage_dir=usage_dir,
            cache_path=cache_path,
            model=args.agent_model,
            workers=args.workers,
        )

    evaluate_run(
        dataset_dir=dataset_dir,
        input_csv=input_csv,
        pred_csv=output_csv,
        traces_dir=traces_dir,
        eval_md_path=eval_md,
        usage_dir=usage_dir,
        with_llm_judge=not args.deterministic_only,
        judge_model=args.judge_model,
        workers=args.workers,
        compare_sample_path=_abs(Path(args.compare_sample)) if args.compare_sample else None,
        golden_expectations_path=golden_exp,
    )


if __name__ == "__main__":
    main()
