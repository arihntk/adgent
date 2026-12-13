"""CLI entry point for the Marketing Budget Allocation Agent."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

# Allow running directly as `python3 code/main.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agent.creative_inspector import CreativeInspector
from agent.db import DatasetRepository
from agent.gemini_client import GeminiClient, load_dotenv_if_present
from agent.planner import CampaignPlannerAgent
from agent.tools import EvidenceTools
from agent.usage_tracker import UsageTracker
from agent.verifier import compact_json


OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _format_number(val: Any) -> Any:
    if val is None:
        return ""
    f = float(val)
    if abs(f - round(f)) < 1e-6:
        return int(round(f))
    return round(f, 2)


def _plan_to_csv_row(case_id: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "case_id": case_id,
        "allocations_json": compact_json(plan["allocations_json"]),
        "unallocated_budget_usd": _format_number(plan["unallocated_budget_usd"]),
        "decision_metrics_json": compact_json(plan["decision_metrics_json"]),
        "creative_recommendations_json": compact_json(plan["creative_recommendations_json"]),
        "comparisons_json": compact_json(plan["comparisons_json"]),
        "evidence_refs_json": compact_json(plan["evidence_refs_json"]),
        "rationale": str(plan["rationale"]).replace("\r\n", " ").replace("\n", " ").strip(),
    }


def prewarm_creative_cache(
    repo: DatasetRepository,
    tools: EvidenceTools,
    inspector: CreativeInspector,
    *,
    campaign_ids: Optional[set[str]] = None,
    workers: int = 4,
    refresh: bool = False,
) -> None:
    """Inspect each unique media asset once in parallel before running case planners."""
    if campaign_ids:
        ph = ",".join("?" for _ in sorted(campaign_ids))
        all_ads = repo.query(
            "ads",
            f"SELECT * FROM ads WHERE campaign_id IN ({ph}) ORDER BY ad_id",
            tuple(sorted(campaign_ids)),
        )
    else:
        all_ads = repo.query("ads", "SELECT * FROM ads ORDER BY ad_id")
    seen_media: set[str] = set()
    unique_ads: List[Dict[str, Any]] = []
    for ad in all_ads:
        mp = ad.get("media_path")
        if not mp:
            continue
        if mp not in seen_media:
            seen_media.add(mp)
            unique_ads.append(ad)

    to_run = [
        ad for ad in unique_ads if refresh or (ad["media_path"] not in inspector._cache)
    ]
    if not to_run:
        print(f"[creative] All {len(unique_ads)} unique media assets already cached.")
        return

    print(f"[creative] Inspecting {len(to_run)} unique media assets with VLM ({workers} workers)...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(inspector.inspect_ad, ad, refresh=refresh): ad["ad_id"] for ad in to_run}
        done = 0
        for fut in as_completed(futs):
            aid = futs[fut]
            fut.result()
            done += 1
            if done % 15 == 0 or done == len(to_run):
                print(f"[creative] Completed {done}/{len(to_run)} (latest: {aid})")


def write_output_csv(output_path: Path, rows: List[Dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Campaign Planning Agent.")
    parser.add_argument("--dataset-dir", default="dataset", help="Dataset directory containing SQLite DBs, briefs, and media.")
    parser.add_argument("--input", default="dataset/marketing_requests.csv", help="Input requests CSV path.")
    parser.add_argument("--output", default="output.csv", help="Output CSV path.")
    parser.add_argument("--traces-dir", default="code/traces", help="Directory to store per-case traces.")
    parser.add_argument("--usage-dir", default="code/evaluation", help="Directory for usage_report.md and usage_events.json.")
    parser.add_argument("--cache-path", default=None, help="Optional path for creative inspection cache JSON.")
    parser.add_argument("--model", default=None, help="Override Gemini planner model.")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent worker threads.")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N requests.")
    parser.add_argument("--case-ids", nargs="*", default=None, help="Run only specific case_ids.")
    parser.add_argument("--refresh-creatives", action="store_true", help="Re-inspect all media assets.")
    parser.add_argument("--skip-existing-traces", action="store_true", help="Reuse valid trace JSONs already in traces-dir.")
    args = parser.parse_args()

    load_dotenv_if_present()
    repo = DatasetRepository(dataset_dir=Path(args.dataset_dir))
    usage_tracker = UsageTracker()
    client = GeminiClient(usage_tracker=usage_tracker)
    client.ensure_api_key()

    traces_dir = Path(args.traces_dir)
    if not traces_dir.is_absolute():
        traces_dir = repo.repo_root / traces_dir
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = repo.repo_root / output_path
    usage_dir = Path(args.usage_dir)
    if not usage_dir.is_absolute():
        usage_dir = repo.repo_root / usage_dir
    if args.cache_path:
        cache_path = Path(args.cache_path)
        if not cache_path.is_absolute():
            cache_path = repo.repo_root / cache_path
    elif Path(args.dataset_dir) != Path("dataset"):
        cache_path = usage_dir / "creative_inspections_cache.json"
    else:
        cache_path = None

    tools = EvidenceTools(repo)
    inspector = CreativeInspector(repo, client=client, cache_path=cache_path)
    planner = CampaignPlannerAgent(repo, tools, inspector, client, model=args.model)

    df = repo.load_requests(Path(args.input))
    if args.case_ids:
        df = df[df["case_id"].isin(args.case_ids)]
    if args.limit is not None:
        df = df.head(args.limit)
    requests_list = df.to_dict(orient="records")

    # Pre-warm multimodal creative cache once per unique asset
    target_campaigns = (
        {str(r["campaign_id"]) for r in requests_list}
        if (args.case_ids or args.limit is not None)
        else None
    )
    prewarm_creative_cache(
        repo,
        tools,
        inspector,
        campaign_ids=target_campaigns,
        workers=min(4, args.workers),
        refresh=args.refresh_creatives,
    )

    results_by_case: Dict[str, Dict[str, Any]] = {}
    pending_rows: List[Dict[str, Any]] = []

    for row in requests_list:
        cid = str(row["case_id"])
        trace_file = traces_dir / f"{cid}.json"
        if args.skip_existing_traces and trace_file.is_file():
            try:
                tr = json.loads(trace_file.read_text(encoding="utf-8"))
                if tr.get("final_plan") and tr.get("final_valid"):
                    results_by_case[cid] = _plan_to_csv_row(cid, tr["final_plan"])
                    continue
            except Exception:
                pass
        pending_rows.append(row)

    print(
        f"[planner] Running {len(pending_rows)} requests "
        f"({len(results_by_case)} reused from valid traces) with model={planner.model}, workers={args.workers}..."
    )

    if pending_rows:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(planner.plan_case, row, traces_dir): str(row["case_id"]) for row in pending_rows}
            done = 0
            failures = 0
            for fut in as_completed(futs):
                cid = futs[fut]
                done += 1
                try:
                    trace_rec = fut.result()
                    results_by_case[cid] = _plan_to_csv_row(cid, trace_rec["final_plan"])
                    if not trace_rec["final_valid"]:
                        print(f"[warn] {cid} finished with verifier warnings: {trace_rec['verifier_history'][-1]['errors']}")
                except Exception as exc:
                    failures += 1
                    print(f"[error] {cid} failed: {exc}")
                if done % 20 == 0 or done == len(pending_rows):
                    print(f"[planner] Progress: {done}/{len(pending_rows)} (failures={failures})")

    ordered_csv_rows = [results_by_case[str(r["case_id"])] for r in requests_list if str(r["case_id"]) in results_by_case]
    write_output_csv(output_path, ordered_csv_rows)
    print(f"[done] Wrote {len(ordered_csv_rows)} rows to {output_path}")

    usage_tracker.save_json(usage_dir / "usage_events.json")
    usage_md = usage_tracker.render_markdown_report(
        num_requests=len(requests_list),
        run_label=f"Agent Run ({Path(args.input).name})",
    )
    (usage_dir / "usage_report.md").write_text(usage_md, encoding="utf-8")
    print(f"[done] Wrote usage report to {usage_dir / 'usage_report.md'}")


if __name__ == "__main__":
    main()
