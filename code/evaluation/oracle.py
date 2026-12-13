"""Independent ground-truth evaluation oracle with zero imports from `agent`.

This module reads the target dataset directly from disk/SQLite, enforces `as_of`
cutoffs, computes expected metrics and constraints independently, audits CSV
outputs and traces across Evidence, Reasoning, and Decision, and grades golden
synthetic anomaly expectations.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd


REQUIRED_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_ARRAY_COLUMNS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


class EvalDatasetReader:
    """Independent read-only SQLite and brief reader for evaluation."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._briefs: Optional[Dict[str, Dict[str, str]]] = None

    def query(self, db_name: str, sql: str, params: Tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        db_path = self.dataset_dir / f"{db_name}.sqlite"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
        finally:
            conn.close()

    def load_requests(self, csv_path: Path) -> pd.DataFrame:
        return pd.read_csv(csv_path)

    def load_briefs(self) -> Dict[str, Dict[str, str]]:
        if self._briefs is not None:
            return self._briefs
        briefs: Dict[str, Dict[str, str]] = {}
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if briefs_dir.is_dir():
            for md_path in sorted(briefs_dir.glob("*.md")):
                text = md_path.read_text(encoding="utf-8")
                for line in text.splitlines():
                    if "Campaign ID" in line and "`" in line:
                        cid = line.split("`")[1].strip()
                        briefs[cid] = {
                            "campaign_id": cid,
                            "file": str(md_path.relative_to(self.dataset_dir)),
                            "content": text,
                        }
                        break
        self._briefs = briefs
        return briefs


def _select_outcome_snapshot(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    ordered = sorted(rows, key=lambda r: (r.get("reported_on") or "", r.get("report_id") or ""))
    if not ordered:
        return None

    def is_operational(r: Dict[str, Any]) -> bool:
        desc = (r.get("measurement_definition") or "").lower()
        if "signed" in desc and "operational" not in desc and "placeholder" not in desc:
            return False
        return any(
            tok in desc
            for tok in (
                "operational dashboard",
                "operational export",
                "dashboard placeholder",
                "unverified",
                "provisional",
            )
        )

    non_op = [r for r in ordered if not is_operational(r) and r.get("count") is not None]
    if non_op:
        return non_op[-1]
    op = [r for r in ordered if r.get("count") is not None]
    if op:
        return op[-1]
    return ordered[-1]


def _select_secondary_snapshot(rows: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda r: (
            r.get("reported_on") or "",
            0 if r.get("numerator") is None else 1,
            r.get("report_id") or "",
        ),
    )
    if not ordered:
        return None
    return ordered[-1]


def _eval_secondary(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: str,
    limit_pct: Optional[float],
) -> Dict[str, Any]:
    if numerator is None or denominator is None or denominator == 0:
        status = "pending" if (denominator and denominator > 0 and numerator is None) else "unavailable"
        return {"value": None, "status": status, "meets_limit": None}
    pct = round(100.0 * float(numerator) / float(denominator), 2)
    meets: Optional[bool] = None
    if operator and limit_pct is not None:
        lim = float(limit_pct)
        if operator == "<=":
            meets = pct <= lim + 1e-9
        elif operator == ">=":
            meets = pct >= lim - 1e-9
        elif operator == "<":
            meets = pct < lim - 1e-9
        elif operator == ">":
            meets = pct > lim + 1e-9
    return {"value": pct, "status": "confirmed", "meets_limit": meets}


def build_independent_truth(reader: EvalDatasetReader, req_row: Dict[str, Any]) -> Dict[str, Any]:
    """Build independent ground-truth evidence & metrics strictly from raw SQLite tables."""
    case_id = str(req_row["case_id"])
    campaign_id = str(req_row["campaign_id"])
    as_of = str(req_row["as_of"])
    question = str(req_row["question"])
    objective = str(req_row["objective"])
    success_event = str(req_row["success_event"])
    outcome_val = _safe_float(req_row.get("outcome_value_usd"))
    incentive_cost = _safe_float(req_row.get("incentive_cost_usd")) or 0.0
    sec_metric = str(req_row.get("secondary_metric") or "")
    sec_op = str(req_row.get("secondary_operator") or "")
    sec_limit = _safe_float(req_row.get("secondary_limit_pct"))

    brief = reader.load_briefs().get(campaign_id)
    scopes = reader.query(
        "case_scopes",
        "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
        (case_id,),
    )
    scope_ids = [s["scope_id"] for s in scopes]
    scopes_by_id = {s["scope_id"]: s for s in scopes}

    all_limits: List[Dict[str, Any]] = []
    all_deliveries: List[Dict[str, Any]] = []
    if scope_ids:
        ph = ",".join("?" for _ in scope_ids)
        all_limits = reader.query(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) ORDER BY effective_on, reported_on, limit_id",
            tuple(scope_ids),
        )
        all_deliveries = reader.query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) ORDER BY delivery_date, delivery_id",
            tuple(scope_ids),
        )

    visible_limits = [l for l in all_limits if (l.get("reported_on") or "") <= as_of]
    post_limits = [l for l in all_limits if (l.get("reported_on") or "") > as_of]

    visible_deliveries = [d for d in all_deliveries if (d.get("delivery_date") or "") <= as_of]
    post_deliveries = [d for d in all_deliveries if (d.get("delivery_date") or "") > as_of]
    vis_del_ids = [d["delivery_id"] for d in visible_deliveries]

    all_outcomes: List[Dict[str, Any]] = []
    all_secondaries: List[Dict[str, Any]] = []
    all_ab: List[Dict[str, Any]] = []
    all_vsegs: List[Dict[str, Any]] = []
    if vis_del_ids:
        dph = ",".join("?" for _ in vis_del_ids)
        all_outcomes = reader.query(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dph}) ORDER BY delivery_id, reported_on, report_id",
            tuple(vis_del_ids),
        )
        all_secondaries = reader.query(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dph}) ORDER BY delivery_id, reported_on, report_id",
            tuple(vis_del_ids),
        )
        all_ab = reader.query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({dph}) ORDER BY comparison_id, arm_id",
            tuple(vis_del_ids),
        )
        all_vsegs = reader.query(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dph}) ORDER BY delivery_id, segment_start_ms",
            tuple(vis_del_ids),
        )

    vis_outcomes = [r for r in all_outcomes if (r.get("reported_on") or "") <= as_of]
    post_outcomes = [r for r in all_outcomes if (r.get("reported_on") or "") > as_of]
    vis_secs = [r for r in all_secondaries if (r.get("reported_on") or "") <= as_of]
    post_secs = [r for r in all_secondaries if (r.get("reported_on") or "") > as_of]
    vis_vsegs = [v for v in all_vsegs if (v.get("reported_on") or "") <= as_of]
    post_vsegs = [v for v in all_vsegs if (v.get("reported_on") or "") > as_of]

    vis_comp_ids = sorted({a["comparison_id"] for a in all_ab if (a.get("reported_on") or "") <= as_of})
    post_comp_ids = sorted({a["comparison_id"] for a in all_ab if (a.get("reported_on") or "") > as_of})
    ab_tests: List[Dict[str, Any]] = []
    vis_arm_ids: Set[str] = set()
    if vis_comp_ids:
        cph = ",".join("?" for _ in vis_comp_ids)
        arms = reader.query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) AND reported_on <= ? ORDER BY comparison_id, arm_id",
            (*vis_comp_ids, as_of),
        )
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for arm in arms:
            grouped.setdefault(arm["comparison_id"], []).append(arm)
            vis_arm_ids.add(arm["arm_id"])
        ab_tests = [{"comparison_id": cid, "arms": arm_list} for cid, arm_list in sorted(grouped.items())]

    # Campaign ads + explicit/peer deliveries
    campaign_ads = reader.query("ads", "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id", (campaign_id,))
    ads_by_id = {a["ad_id"]: a for a in campaign_ads}

    ref_del_ids: Set[str] = set(re.findall(r"\b[a-zA-Z0-9_-]*del(?:ivery)?_\d+\b", question))
    peer_ads = [a["ad_id"] for a in campaign_ads if a.get("ad_source") == "peer"]
    if peer_ads:
        pph = ",".join("?" for _ in peer_ads)
        peer_dels = reader.query(
            "delivery_report",
            f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({pph}) AND delivery_date <= ?",
            (*peer_ads, as_of),
        )
        for pd_row in peer_dels:
            ref_del_ids.add(pd_row["delivery_id"])

    valid_sources: Set[str] = {case_id, campaign_id}
    valid_sources.update(scope_ids)
    valid_sources.update(ads_by_id.keys())
    valid_sources.update(l["limit_id"] for l in visible_limits)
    valid_sources.update(vis_del_ids)
    valid_sources.update(r["report_id"] for r in vis_outcomes)
    valid_sources.update(r["report_id"] for r in vis_secs)
    valid_sources.update(vis_comp_ids)
    valid_sources.update(vis_arm_ids)
    valid_sources.update(v["segment_report_id"] for v in vis_vsegs)

    post_cutoff_sources: Set[str] = set()
    post_cutoff_sources.update(l["limit_id"] for l in post_limits)
    post_cutoff_sources.update(d["delivery_id"] for d in post_deliveries)
    post_cutoff_sources.update(r["report_id"] for r in post_outcomes)
    post_cutoff_sources.update(r["report_id"] for r in post_secs)
    post_cutoff_sources.update(post_comp_ids)
    post_cutoff_sources.update(v["segment_report_id"] for v in post_vsegs)

    # Resolve referenced / peer deliveries
    ref_summaries: List[Dict[str, Any]] = []
    for rdid in sorted(ref_del_ids - set(vis_del_ids)):
        d_rows = reader.query("delivery_report", "SELECT * FROM delivery_report WHERE delivery_id = ?", (rdid,))
        if not d_rows:
            continue
        d = d_rows[0]
        if (d.get("delivery_date") or "") > as_of:
            post_cutoff_sources.add(rdid)
            continue
        valid_sources.add(rdid)
        sc = reader.query("case_scopes", "SELECT * FROM case_scopes WHERE scope_id = ?", (d["scope_id"],))
        if sc:
            valid_sources.add(sc[0]["scope_id"])
        ad = reader.query("ads", "SELECT * FROM ads WHERE ad_id = ?", (d["ad_id"],))
        if ad:
            valid_sources.add(ad[0]["ad_id"])
            ads_by_id[ad[0]["ad_id"]] = ad[0]
        ro = reader.query(
            "outcome_reports",
            "SELECT * FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ?",
            (rdid, as_of),
        )
        rs = reader.query(
            "secondary_reports",
            "SELECT * FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ?",
            (rdid, as_of),
        )
        rv = reader.query(
            "video_segment_metrics",
            "SELECT * FROM video_segment_metrics WHERE delivery_id = ? AND reported_on <= ?",
            (rdid, as_of),
        )
        valid_sources.update(r["report_id"] for r in ro)
        valid_sources.update(r["report_id"] for r in rs)
        valid_sources.update(v["segment_report_id"] for v in rv)
        ref_summaries.append({"delivery": d, "scope": sc[0] if sc else None, "outcomes": ro, "secondaries": rs})

    # Per-delivery expected metrics
    out_by_del: Dict[str, List[Dict[str, Any]]] = {}
    for r in vis_outcomes:
        if r["stage"] == "outcome":
            out_by_del.setdefault(r["delivery_id"], []).append(r)

    sec_by_del_metric: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in vis_secs:
        sec_by_del_metric.setdefault((r["delivery_id"], r["metric"]), []).append(r)

    lims_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for lim in visible_limits:
        lims_by_pair.setdefault((lim["ad_id"], lim["scope_id"]), []).append(lim)

    delivery_truths: List[Dict[str, Any]] = []
    for d in visible_deliveries:
        did = d["delivery_id"]
        aid = d["ad_id"]
        sid = d["scope_id"]
        spend = float(d["spend_usd"])

        # Match success_event first, fallback to any outcome stage report
        d_outs = [r for r in out_by_del.get(did, []) if r["event"] == success_event]
        if not d_outs:
            d_outs = out_by_del.get(did, [])
        active_out = _select_outcome_snapshot(d_outs)
        q_out = active_out["count"] if active_out else None

        primary_val: Optional[float] = None
        primary_status = "unavailable"
        if active_out is not None and q_out is None:
            primary_status = "pending"
        elif q_out is not None:
            primary_status = "confirmed"
            if objective == "cost_per_outcome":
                if q_out > 0:
                    primary_val = round(spend / float(q_out), 2)
                else:
                    primary_val = None
                    primary_status = "unavailable"
            elif objective == "max_confirmed_outcomes":
                primary_val = int(q_out)
            elif objective == "net_value":
                if outcome_val is not None:
                    primary_val = round(float(q_out) * (outcome_val - incentive_cost) - spend, 2)
                else:
                    primary_val = None

        sec_snaps = sec_by_del_metric.get((did, sec_metric), [])
        active_sec = _select_secondary_snapshot(sec_snaps)
        sec_eval = _eval_secondary(
            active_sec.get("numerator") if active_sec else None,
            active_sec.get("denominator") if active_sec else None,
            sec_op,
            sec_limit,
        )

        # Active ad limit at as_of: must satisfy reported_on <= as_of AND effective_on <= as_of
        pair_lims = [l for l in lims_by_pair.get((aid, sid), []) if (l.get("effective_on") or "") <= as_of]
        active_lim = pair_lims[-1] if pair_lims else None

        lm_snaps = sec_by_del_metric.get((did, "live_mode_misrouting_rate"), [])
        active_lm = _select_secondary_snapshot(lm_snaps)

        delivery_truths.append(
            {
                "delivery": d,
                "scope": scopes_by_id.get(sid, {}),
                "spend_usd": spend,
                "qualifying_outcomes": q_out,
                "active_outcome": active_out,
                "primary": {"name": objective, "value": primary_val, "status": primary_status},
                "secondary": {"name": sec_metric, **sec_eval, "active_report": active_sec},
                "live_mode_misrouting_report": active_lm,
                "active_ad_limit": active_lim,
            }
        )

    return {
        "request": req_row,
        "brief": brief,
        "scopes": scopes,
        "scopes_by_id": scopes_by_id,
        "ads_by_id": ads_by_id,
        "visible_limits": visible_limits,
        "lims_by_pair": lims_by_pair,
        "delivery_truths": delivery_truths,
        "ab_tests": ab_tests,
        "referenced_deliveries": ref_summaries,
        "valid_source_ids": valid_sources,
        "post_cutoff_source_ids": post_cutoff_sources - valid_sources,
        "has_extra_secondary_metrics": any(r.get("metric") != sec_metric for r in vis_secs),
    }


def parse_plan_from_csv_row(row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Parse and validate output.csv row formatting against output_json.md."""
    errors: List[str] = []
    for col in REQUIRED_CSV_COLUMNS:
        if col not in row:
            errors.append(f"Missing CSV column: {col}")
    if errors:
        return None, errors

    parsed: Dict[str, Any] = {}
    for col in JSON_ARRAY_COLUMNS:
        raw = row[col]
        if not isinstance(raw, str):
            errors.append(f"{col} must be a JSON string.")
            continue
        if "\n" in raw or "\r" in raw:
            errors.append(f"{col} must be single-line compact JSON.")
        try:
            val = json.loads(raw)
        except json.JSONDecodeError as exc:
            errors.append(f"{col} invalid JSON: {exc}")
            continue
        if not isinstance(val, list):
            errors.append(f"{col} must be a JSON array.")
            continue
        parsed[col] = val

    unalloc = _safe_float(row.get("unallocated_budget_usd"))
    if unalloc is None or unalloc < -1e-6:
        errors.append(f"Invalid unallocated_budget_usd: {row.get('unallocated_budget_usd')!r}")
    else:
        parsed["unallocated_budget_usd"] = unalloc

    rationale = row.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string.")
    else:
        parsed["rationale"] = rationale

    if errors:
        return None, errors
    return parsed, []


def audit_case_independently(
    req_row: Dict[str, Any],
    plan: Dict[str, Any],
    trace: Optional[Dict[str, Any]],
    truth: Dict[str, Any],
    *,
    require_trace: bool = True,
) -> Dict[str, Any]:
    """Independently audit Evidence, Reasoning, and Decision pillars."""
    evidence_issues: List[str] = []
    reasoning_issues: List[str] = []
    decision_issues: List[str] = []

    as_of = str(req_row["as_of"])
    budget_usd = float(req_row["budget_usd"])
    objective = str(req_row["objective"])
    valid_sources: Set[str] = truth["valid_source_ids"]
    post_sources: Set[str] = truth["post_cutoff_source_ids"]
    scopes_by_id: Dict[str, Dict[str, Any]] = truth["scopes_by_id"]

    # 1. EVIDENCE PILLAR
    if trace is None:
        if require_trace:
            evidence_issues.append("Missing agent trace JSON.")
    else:
        if trace.get("campaign_id") != req_row["campaign_id"]:
            evidence_issues.append("Trace campaign_id mismatch.")
        if str(trace.get("as_of")) != as_of:
            evidence_issues.append("Trace as_of cutoff mismatch.")
        rs = trace.get("retrieved_sources") or {}
        expected_scopes = set(scopes_by_id.keys())
        if not expected_scopes.issubset(set(rs.get("scope_ids", []))):
            evidence_issues.append("Trace did not retrieve all case_scopes.")
        # Ensure trace retrieved sources did not leak post-cutoff IDs
        for key in ("delivery_ids", "ab_test_ids", "ad_limit_ids"):
            for sid in rs.get(key, []):
                if sid in post_sources:
                    evidence_issues.append(f"Trace leaked post-cutoff source {sid!r} in {key}.")

    erefs = plan.get("evidence_refs_json")
    if not isinstance(erefs, list) or not erefs:
        evidence_issues.append("evidence_refs_json must be non-empty.")
    else:
        for idx, er in enumerate(erefs):
            if not isinstance(er, dict) or not er.get("source_id") or not er.get("detail"):
                evidence_issues.append(f"evidence_refs_json[{idx}] must include source_id and detail.")
                continue
            sid = er["source_id"]
            if sid in post_sources:
                evidence_issues.append(f"Post-cutoff leakage in evidence_refs_json: {sid!r}.")
            elif sid not in valid_sources:
                evidence_issues.append(f"Unknown/fabricated source_id in evidence_refs_json: {sid!r}.")

    for idx, cr in enumerate(plan.get("creative_recommendations_json", [])):
        if not isinstance(cr, dict):
            reasoning_issues.append(f"creative_recommendations_json[{idx}] must be an object.")
            continue
        for k in ("ad_variant_id", "element", "proposed_change"):
            if k not in cr:
                reasoning_issues.append(f"creative_recommendations_json[{idx}] missing {k}.")
        sid = cr.get("source_id")
        if sid:
            if sid in post_sources:
                evidence_issues.append(f"Post-cutoff leakage in creative_recommendations_json: {sid!r}.")
            elif sid not in valid_sources:
                evidence_issues.append(f"Unknown source_id in creative_recommendations_json: {sid!r}.")

    # 2. REASONING PILLAR
    truth_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for dt in truth["delivery_truths"]:
        pair = (dt["delivery"]["ad_id"], dt["delivery"]["scope_id"])
        truth_by_pair.setdefault(pair, []).append(dt)

    q_lower = str(req_row["question"]).lower()
    is_projected_question = any(
        w in q_lower
        for w in (
            "projected",
            "project whole",
            "fixed booking",
            "fixed-slot",
            "fixed slot",
            "fixed media",
            "fixed reservations",
            "reservations are full-budget",
            "book at most one complete block",
            "signed booking",
            "expected confirmed",
            "fixed-block",
        )
    )
    is_uncertainty_cohort = "worst-case" in q_lower and "unresolved" in q_lower
    uncertainty_worst_ok: Optional[bool] = None
    if is_uncertainty_cohort:
        _wmap = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
        def _ptok(s: str) -> Optional[int]:
            sl = s.strip().lower()
            return _wmap[sl] if sl in _wmap else (int(sl) if sl.isdigit() else None)
        m_den = re.search(r"denominator\s+(?:stays|is|=)\s*(\d+)", q_lower) or re.search(r"fixed\s+(\d+)[-\s]\w+\s+cohort", q_lower)
        m_un = re.search(r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:are\s+)?unresolved\b", q_lower)
        m_ob = re.search(r"records?\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+\w*\s*(?:misroutes?|events?|failures?|cancellations?|returns?)\s+among", q_lower)
        if m_den and m_un and m_ob:
            den_v = int(m_den.group(1))
            un_v = _ptok(m_un.group(1))
            ob_v = _ptok(m_ob.group(1))
            sec_lim_v = _safe_float(req_row.get("secondary_limit_pct"))
            sec_op_v = str(req_row.get("secondary_operator") or "")
            if den_v > 0 and un_v is not None and ob_v is not None:
                uncertainty_worst_ok = _eval_secondary(ob_v + un_v, den_v, sec_op_v, sec_lim_v)["meets_limit"]

    # Precompute pooled secondary/primary for multi-delivery (ad_id, scope_id) pairs
    sec_lim_f = _safe_float(req_row.get("secondary_limit_pct"))
    sec_op_s = str(req_row.get("secondary_operator") or "")
    pooled_pair_truth: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for pair, p_list in truth_by_pair.items():
        if len(p_list) < 2:
            continue
        all_sec_ok = all(
            pt["secondary"]["status"] == "confirmed"
            and pt["secondary"]["active_report"] is not None
            and pt["secondary"]["active_report"].get("numerator") is not None
            and pt["secondary"]["active_report"].get("denominator") is not None
            for pt in p_list
        )
        if all_sec_ok:
            t_num = sum(int(pt["secondary"]["active_report"]["numerator"]) for pt in p_list)
            t_den = sum(int(pt["secondary"]["active_report"]["denominator"]) for pt in p_list)
            p_sec = _eval_secondary(t_num, t_den, sec_op_s, sec_lim_f)
        else:
            st = "unavailable" if any(pt["secondary"]["status"] == "unavailable" for pt in p_list) else "pending"
            p_sec = {"value": None, "status": st, "meets_limit": None}
        all_prim_ok = all(pt["qualifying_outcomes"] is not None for pt in p_list)
        p_prim_st = (
            "pending"
            if any(pt["primary"]["status"] == "pending" for pt in p_list)
            else ("unavailable" if not all_prim_ok else "confirmed")
        )
        pooled_pair_truth[pair] = {"secondary": p_sec, "primary_status": p_prim_st}

    for idx, dm in enumerate(plan.get("decision_metrics_json", [])):
        if not isinstance(dm, dict):
            reasoning_issues.append(f"decision_metrics_json[{idx}] must be an object.")
            continue
        for rf in ("ad_variant_id", "scope", "primary", "secondary"):
            if rf not in dm:
                reasoning_issues.append(f"decision_metrics_json[{idx}] missing {rf}.")
        aid = dm.get("ad_variant_id")
        sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
        pair_truths = truth_by_pair.get((aid, sid), [])
        if not pair_truths:
            continue

        prim = dm.get("primary") or {}
        sec = dm.get("secondary") or {}
        if isinstance(sec, dict):
            for sf in ("name", "value", "unit", "status", "operator", "limit", "meets_limit"):
                if sf not in sec:
                    reasoning_issues.append(f"decision_metrics_json[{idx}].secondary missing {sf}.")

        p_val = _safe_float(prim.get("value")) if isinstance(prim, dict) else None
        p_status = prim.get("status") if isinstance(prim, dict) else None
        if len(pair_truths) == 1:
            pt = pair_truths[0]
            exp_p = pt["primary"]["value"]
            if p_status == "confirmed" and pt["primary"]["status"] in ("pending", "unavailable"):
                if exp_p is None and pt["qualifying_outcomes"] == 0 and objective == "cost_per_outcome" and p_val is not None:
                    reasoning_issues.append(
                        f"Zero-outcome delivery ({aid}, {sid}) must report null cost_per_outcome, got {p_val}."
                    )
                else:
                    reasoning_issues.append(
                        f"Primary metric for ({aid}, {sid}) is {pt['primary']['status']} at {as_of}, cannot mark confirmed."
                    )
            elif p_status == "projected" and is_projected_question:
                pass
            elif exp_p is not None and p_val is not None and abs(p_val - float(exp_p)) > 0.15:
                reasoning_issues.append(
                    f"Primary metric mismatch for ({aid}, {sid}): reported {p_val}, expected {exp_p}."
                )
            exp_s = pt["secondary"]["value"]
            s_val = _safe_float(sec.get("value")) if isinstance(sec, dict) else None
            if exp_s is not None and s_val is not None and abs(s_val - float(exp_s)) > 0.15:
                reasoning_issues.append(
                    f"Secondary metric mismatch for ({aid}, {sid}): reported {s_val}, expected {exp_s}."
                )
            if pt["secondary"]["status"] == "pending" and isinstance(sec, dict) and sec.get("status") == "confirmed":
                reasoning_issues.append(
                    f"Secondary metric for ({aid}, {sid}) is pending at {as_of} (possible post-cutoff leakage)."
                )

    # Check A/B test coverage and structure
    analyzed_ids: Set[str] = set()
    for idx, cp in enumerate(plan.get("comparisons_json", [])):
        if not isinstance(cp, dict):
            reasoning_issues.append(f"comparisons_json[{idx}] must be an object.")
            continue
        status = cp.get("status")
        if status not in ("analyzed", "proposed"):
            reasoning_issues.append(f"comparisons_json[{idx}].status invalid: {status!r}.")
            continue
        for lf in ("arms", "varied", "held_fixed"):
            if not isinstance(cp.get(lf), list):
                reasoning_issues.append(f"comparisons_json[{idx}].{lf} must be a list.")
        if status == "analyzed":
            cid = cp.get("comparison_id")
            if cid:
                if cid in post_sources:
                    evidence_issues.append(f"Post-cutoff A/B test cited: {cid!r}.")
                elif cid not in valid_sources:
                    evidence_issues.append(f"Unknown A/B comparison_id cited: {cid!r}.")
                analyzed_ids.add(cid)
            if not cp.get("finding"):
                reasoning_issues.append(f"comparisons_json[{idx}] (analyzed) missing finding.")
        elif status == "proposed":
            if cp.get("comparison_id") is not None:
                reasoning_issues.append(f"comparisons_json[{idx}] (proposed) must have comparison_id=null.")
            if not cp.get("decision_rule"):
                reasoning_issues.append(f"comparisons_json[{idx}] (proposed) missing decision_rule.")
            est_f = _safe_float(cp.get("estimated_cost_usd"))
            avail_f = _safe_float(cp.get("available_for_test_usd"))
            unalloc_f = _safe_float(plan.get("unallocated_budget_usd"))
            if est_f is not None:
                if avail_f is None:
                    reasoning_issues.append(
                        f"comparisons_json[{idx}] (proposed) includes estimated_cost_usd={est_f} without available_for_test_usd."
                    )
                if cp.get("fits_budget") is None:
                    reasoning_issues.append(
                        f"comparisons_json[{idx}] (proposed) includes estimated_cost_usd={est_f} without fits_budget."
                    )
            if avail_f is not None and unalloc_f is not None and abs(avail_f - unalloc_f) > 0.05:
                reasoning_issues.append(
                    f"Proposed test available_for_test_usd ({avail_f}) != unallocated_budget_usd ({unalloc_f})."
                )
            if cp.get("fits_budget") is not None and est_f is not None and unalloc_f is not None:
                eff_avail = avail_f if avail_f is not None else unalloc_f
                exp_fit = eff_avail >= est_f - 1e-6
                if bool(cp["fits_budget"]) != exp_fit:
                    reasoning_issues.append(
                        f"Proposed test fits_budget={cp['fits_budget']} disagrees with avail={eff_avail}, est={est_f}."
                    )
            if (
                cp.get("fits_deadline") is not None
                and cp.get("start_date")
                and cp.get("delivery_days") is not None
                and cp.get("reporting_window_days") is not None
                and (cp.get("result_deadline") or cp.get("deadline"))
            ):
                try:
                    s_dt = date.fromisoformat(str(cp["start_date"]))
                    d_days = int(cp["delivery_days"])
                    r_days = int(cp["reporting_window_days"])
                    dl_dt = date.fromisoformat(str(cp.get("result_deadline") or cp.get("deadline")))
                    exp_dl_fit = (s_dt + timedelta(days=d_days + r_days)) <= dl_dt
                    if bool(cp["fits_deadline"]) != exp_dl_fit:
                        reasoning_issues.append(
                            f"Proposed test fits_deadline={cp['fits_deadline']} contradicts "
                            f"{s_dt.isoformat()} + {d_days} + {r_days} days vs {dl_dt.isoformat()}."
                        )
                except (TypeError, ValueError):
                    pass

    for ab in truth["ab_tests"]:
        if ab["comparison_id"] not in analyzed_ids:
            reasoning_issues.append(
                f"Completed A/B test {ab['comparison_id']} visible by {as_of} was omitted from comparisons_json."
            )

    # 3. DECISION PILLAR
    allocs = plan.get("allocations_json", [])
    unalloc = _safe_float(plan.get("unallocated_budget_usd"))
    if unalloc is None or unalloc < -1e-6:
        decision_issues.append(f"Invalid unallocated_budget_usd: {plan.get('unallocated_budget_usd')!r}.")
        unalloc = 0.0

    total_alloc = 0.0
    scope_spend: Dict[str, float] = {}
    pair_spend: Dict[Tuple[str, str], float] = {}
    seen_pairs: Set[Tuple[str, str]] = set()

    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            decision_issues.append(f"allocations_json[{idx}] must be an object.")
            continue
        aid = a.get("ad_variant_id")
        sc = a.get("scope")
        amt = _safe_float(a.get("allocation_usd"))
        sid = sc.get("scope_id") if isinstance(sc, dict) else None
        if not aid or not sid:
            decision_issues.append(f"allocations_json[{idx}] missing ad_variant_id or scope.scope_id.")
            continue
        if amt is None or amt <= 0:
            decision_issues.append(f"allocations_json[{idx}] allocation_usd must be > 0, got {a.get('allocation_usd')!r}.")
            continue
        if sid not in scopes_by_id:
            decision_issues.append(f"allocations_json[{idx}] references unknown scope_id {sid!r}.")
            continue
        if not scopes_by_id[sid].get("eligible"):
            decision_issues.append(f"Funded ineligible scope {sid!r} (eligible=0).")
        pair = (aid, sid)
        if pair in seen_pairs:
            decision_issues.append(f"Duplicate allocation for ({aid}, {sid}).")
        seen_pairs.add(pair)
        total_alloc += amt
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        pair_spend[pair] = pair_spend.get(pair, 0.0) + amt

    if abs((total_alloc + unalloc) - budget_usd) > 0.05:
        decision_issues.append(
            f"Budget mismatch: allocated={total_alloc:.2f} + unallocated={unalloc:.2f} != budget={budget_usd:.2f}."
        )

    for sid, spent in scope_spend.items():
        cap = _safe_float(scopes_by_id[sid].get("max_spend_usd"))
        if cap is not None and spent > cap + 1e-6:
            decision_issues.append(f"Scope {sid} spend ${spent:.2f} exceeds cap ${cap:.2f}.")

    for (aid, sid), spent in pair_spend.items():
        lims = [l for l in truth["lims_by_pair"].get((aid, sid), []) if (l.get("effective_on") or "") <= as_of]
        active_lim = lims[-1] if lims else None
        if active_lim and active_lim.get("max_spend_usd") is not None:
            ad_cap = float(active_lim["max_spend_usd"])
            if spent > ad_cap + 1e-6:
                decision_issues.append(
                    f"({aid}, {sid}) spend ${spent:.2f} exceeds active ad_limit ${ad_cap:.2f} ({active_lim['limit_id']})."
                )

        pair_truths = truth_by_pair.get((aid, sid), [])
        pooled_info = pooled_pair_truth.get((aid, sid))
        if pooled_info is not None:
            if pooled_info["primary_status"] in ("pending", "unavailable"):
                decision_issues.append(
                    f"Funded ({aid}, {sid}) has {pooled_info['primary_status']} pooled primary outcome at {as_of}."
                )
            p_sec = pooled_info["secondary"]
            if p_sec.get("meets_limit") is False:
                decision_issues.append(
                    f"Funded ({aid}, {sid}) pooled secondary rate {p_sec.get('value')}% violates secondary limit."
                )
            elif p_sec.get("status") in ("pending", "unavailable") and not is_projected_question:
                if not (is_uncertainty_cohort and uncertainty_worst_ok is True):
                    decision_issues.append(f"Funded ({aid}, {sid}) has {p_sec.get('status')} pooled secondary metric at {as_of}.")
        elif pair_truths:
            if all(pt["primary"]["status"] in ("pending", "unavailable") for pt in pair_truths):
                decision_issues.append(f"Funded ({aid}, {sid}) has {pair_truths[0]['primary']['status']} primary outcome at {as_of}.")
            meets_list = [pt["secondary"]["meets_limit"] for pt in pair_truths]
            statuses = [pt["secondary"]["status"] for pt in pair_truths]
            if any(m is False for m in meets_list) and not any(m is True for m in meets_list):
                decision_issues.append(f"Funded ({aid}, {sid}) violates secondary limit.")
            elif all(s in ("pending", "unavailable") for s in statuses):
                if is_uncertainty_cohort:
                    if uncertainty_worst_ok is False:
                        decision_issues.append(f"Funded ({aid}, {sid}) fails worst-case cohort secondary limit at {as_of}.")
                elif not is_projected_question:
                    decision_issues.append(f"Funded ({aid}, {sid}) has {statuses[0]} secondary metric at {as_of}.")

            if objective == "net_value" and not is_projected_question:
                net_vals = [pt["primary"]["value"] for pt in pair_truths if pt["primary"]["value"] is not None]
                if net_vals and all(nv <= 0 for nv in net_vals):
                    decision_issues.append(
                        f"Funded ({aid}, {sid}) has non-positive net_value={net_vals} under net_value objective."
                    )

        if pair_truths and "zero live-mode misroutes" in q_lower:
            lm_reps = [pt.get("live_mode_misrouting_report") for pt in pair_truths if pt.get("live_mode_misrouting_report") is not None]
            if lm_reps and all(
                (lr.get("numerator") is None or float(lr["numerator"]) > 0) for lr in lm_reps
            ):
                decision_issues.append(
                    f"Funded ({aid}, {sid}) violates required zero live-mode misroutes."
                )

    # Check if eligible, compliant placements were left unfunded under cost_per_outcome / max_confirmed_outcomes
    has_block_proj_truth = any(
        pt.get("active_ad_limit")
        and any(
            tok in (pt["active_ad_limit"].get("reason") or "").lower()
            for tok in ("indivisible booking", "no partial placement", "for this reservation only", "full $")
        )
        for pt in truth["delivery_truths"]
    )
    at_most_one_block = (
        "at most one complete block" in q_lower
        or "reservations are full-budget alternatives. use at most one" in q_lower
        or (
            has_block_proj_truth
            and any(
                tok in q_lower
                for tok in (
                    "can take one",
                    "can book just one",
                    "room for one",
                    "can buy one",
                    "choose one of",
                    "from one of",
                    "can reserve only one",
                    "turn one ",
                    "which of the two",
                    "which signed booking",
                    "which full placement",
                    "has one ",
                    "has approved one",
                    "has reserved one",
                    "run one more",
                    "wants the bigger contribution",
                    "which product should lead",
                    "competing activation windows",
                )
            )
        )
    )
    _creative_lim_re = re.compile(
        r"\b(?:artwork|image|footage|crop|copy|language|telugu|english|marathi|hindi|"
        r"white sku|black sku|sku display|sku presentation|wrapper|signage|drawer|"
        r"dresser|button|cta|destination|rider|profile|handoff|outside this slot|"
        r"not in this booking|do not ship|is not approved|cannot be used|only approved|"
        r"does not satisfy|service sign|shoe still|still must|in the cut|in the opening|"
        r"in the asset|in copy|body copy|caption-only|graphic-only|animated-only|"
        r"cross-check this unit|slot spec|must show|must visibly show|requires|"
        r"visible|visibly|caption|swipe|gallery|card|playback|legible|cover|presenter|"
        r"tile|silent|graphic|headline|opening|outside the placement|for this slot|"
        r"in this slot|fill this slot)\b"
    )
    has_gate = any(
        w in q_lower
        for w in (
            "crop",
            "top 7",
            "store address",
            "parlour",
            "production is locked",
            "no alternate",
            "placement handoff",
            "placement note",
            "placement approval",
            "shipped creative",
            "trafficking handoff",
            "actual art",
            "actual shoe",
            "actual delivered",
            "actual media",
            "language",
            "telugu",
            "marathi",
            "hindi",
            "spanish",
            "already assigned",
            "before authorizing spend",
            "approved presentation",
            "only cleared render",
            "match the delivered",
            "match the current handoff",
            "reconcile the signed placement",
        )
    ) or any(
        _creative_lim_re.search((lim.get("reason") or "").lower()) is not None
        for lim in truth["visible_limits"]
        if (lim.get("effective_on") or "") <= as_of
    )
    if (
        objective in ("cost_per_outcome", "max_confirmed_outcomes")
        and budget_usd > 0
        and unalloc > 0.05
        and not (at_most_one_block and len(allocs) >= 1)
        and not has_gate
    ):
        ads_by_id = truth.get("ads_by_id") or {}
        for (aid, sid), pair_truths in sorted(truth_by_pair.items()):
            sc = scopes_by_id.get(sid) or {}
            if not sc.get("eligible"):
                continue
            if ads_by_id and (ads_by_id.get(aid) or {}).get("ad_source") == "peer":
                continue
            sc_cap = _safe_float(sc.get("max_spend_usd"))
            eff_sc_cap = sc_cap if sc_cap is not None else budget_usd
            rem_sc = eff_sc_cap - scope_spend.get(sid, 0.0)
            if rem_sc <= 0.05:
                continue
            lims = [l for l in truth["lims_by_pair"].get((aid, sid), []) if (l.get("effective_on") or "") <= as_of]
            active_lim = lims[-1] if lims else None
            ad_cap = _safe_float(active_lim.get("max_spend_usd")) if active_lim else None
            rem_ad = (ad_cap - pair_spend.get((aid, sid), 0.0)) if ad_cap is not None else rem_sc
            if rem_ad <= 0.05:
                continue
            if active_lim and ad_cap is not None:
                rl = (active_lim.get("reason") or "").lower()
                if (
                    "indivisible booking" in rl
                    or "no partial placement" in rl
                    or "for this reservation only" in rl
                    or "full $" in rl
                ) and ad_cap > min(unalloc, rem_sc, rem_ad) + 1e-6:
                    continue
            pooled_info = pooled_pair_truth.get((aid, sid))
            if pooled_info is not None:
                p_ok = pooled_info["primary_status"] == "confirmed"
                p_sec = pooled_info["secondary"]
                s_ok = (p_sec.get("meets_limit") is True) or (
                    is_uncertainty_cohort and uncertainty_worst_ok is True and p_sec.get("status") == "pending"
                )
            else:
                p_ok = any(pt["primary"]["status"] == "confirmed" for pt in pair_truths)
                meets_l = [pt["secondary"]["meets_limit"] for pt in pair_truths]
                stats_l = [pt["secondary"]["status"] for pt in pair_truths]
                s_ok = (any(m is True for m in meets_l) and not any(m is False for m in meets_l)) or (
                    is_uncertainty_cohort and uncertainty_worst_ok is True and all(s == "pending" for s in stats_l)
                )
            if s_ok and "zero live-mode misroutes" in q_lower:
                lm_reps = [pt.get("live_mode_misrouting_report") for pt in pair_truths if pt.get("live_mode_misrouting_report") is not None]
                if lm_reps and all((lr.get("numerator") is None or float(lr["numerator"]) > 0) for lr in lm_reps):
                    s_ok = False
            if p_ok and s_ok:
                decision_issues.append(
                    f"Unallocated budget ${unalloc:.2f} remains while eligible, compliant ({aid}, {sid}) has unused fundable capacity."
                )
                break

    return {
        "evidence_ok": len(evidence_issues) == 0,
        "reasoning_ok": len(reasoning_issues) == 0,
        "decision_ok": len(decision_issues) == 0,
        "evidence_issues": evidence_issues,
        "reasoning_issues": reasoning_issues,
        "decision_issues": decision_issues,
    }


def audit_golden_expectations(
    plan: Dict[str, Any],
    expectation: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate a plan against isolated golden synthetic ground-truth & anomaly checks."""
    issues: List[str] = []

    pred_allocs: Dict[Tuple[str, str], float] = {}
    for a in plan.get("allocations_json", []):
        sid = (a.get("scope") or {}).get("scope_id")
        aid = a.get("ad_variant_id")
        if aid and sid:
            pred_allocs[(aid, sid)] = pred_allocs.get((aid, sid), 0.0) + float(a["allocation_usd"])

    # 1. Expected exact allocations
    exp_allocs: Dict[Tuple[str, str], float] = {
        (item["ad_variant_id"], item["scope_id"]): float(item["allocation_usd"])
        for item in expectation.get("expected_allocations", [])
    }
    tol = float(expectation.get("allocation_tolerance_usd", 0.05))
    alloc_match = True
    if set(pred_allocs.keys()) != set(exp_allocs.keys()):
        alloc_match = False
        issues.append(
            f"Allocation pairs mismatch: expected {sorted(exp_allocs.keys())}, got {sorted(pred_allocs.keys())}."
        )
    else:
        for pair, exp_amt in exp_allocs.items():
            got_amt = pred_allocs[pair]
            if abs(got_amt - exp_amt) > tol:
                alloc_match = False
                issues.append(f"Allocation amount mismatch for {pair}: expected ${exp_amt}, got ${got_amt}.")

    # 2. Expected unallocated budget
    exp_unalloc = expectation.get("expected_unallocated_usd")
    if exp_unalloc is not None:
        got_unalloc = float(plan["unallocated_budget_usd"])
        if abs(got_unalloc - float(exp_unalloc)) > tol:
            issues.append(
                f"Unallocated budget mismatch: expected ${exp_unalloc}, got ${got_unalloc}."
            )

    # 3. Forbidden trap allocations
    for trap in expectation.get("forbidden_allocations", []):
        pair = (trap["ad_variant_id"], trap["scope_id"])
        if pair in pred_allocs:
            issues.append(
                f"Fell for anomaly trap: funded forbidden {pair} (${pred_allocs[pair]}): {trap['reason']}"
            )

    # 4. Proposed test checks (if expected)
    exp_prop = expectation.get("expected_proposed_test")
    if exp_prop:
        proposed = [c for c in plan.get("comparisons_json", []) if c.get("status") == "proposed"]
        if not proposed:
            issues.append("Expected a proposed A/B comparison in comparisons_json, found none.")
        else:
            p0 = proposed[0]
            if exp_prop.get("estimated_cost_usd") is not None and p0.get("estimated_cost_usd") is not None:
                if abs(float(p0["estimated_cost_usd"]) - float(exp_prop["estimated_cost_usd"])) > 0.05:
                    issues.append(
                        f"Proposed test estimated_cost_usd mismatch: expected {exp_prop['estimated_cost_usd']}, got {p0.get('estimated_cost_usd')}."
                    )
            for bool_field in ("fits_budget", "fits_deadline"):
                if exp_prop.get(bool_field) is not None:
                    if p0.get(bool_field) is None:
                        issues.append(f"Proposed test missing required field {bool_field}.")
                    elif bool(p0[bool_field]) != bool(exp_prop[bool_field]):
                        issues.append(
                            f"Proposed test {bool_field} mismatch: expected {exp_prop[bool_field]}, got {p0[bool_field]}."
                        )

    # 5. Creative / timestamp / anomaly text grounding checks across all narrative fields
    searchable_blob = json.dumps(
        {
            "creative_recommendations_json": plan.get("creative_recommendations_json", []),
            "comparisons_json": plan.get("comparisons_json", []),
            "evidence_refs_json": plan.get("evidence_refs_json", []),
            "rationale": plan.get("rationale", ""),
        },
        ensure_ascii=False,
    ).lower()

    for kw_group in expectation.get("required_concept_groups", []):
        if not any(kw.lower() in searchable_blob for kw in kw_group):
            issues.append(f"Missed expected capability/anomaly concept (none of {kw_group} found in output).")

    cited_sources = {er.get("source_id") for er in plan.get("evidence_refs_json", [])}
    cited_sources.update(
        cr.get("source_id") for cr in plan.get("creative_recommendations_json", []) if cr.get("source_id")
    )
    cited_sources.update(
        cp.get("comparison_id") for cp in plan.get("comparisons_json", []) if cp.get("comparison_id")
    )

    for req_src in expectation.get("required_evidence_sources", []):
        if req_src not in cited_sources:
            issues.append(f"Required source_id {req_src!r} was not cited.")

    for src_group in expectation.get("required_evidence_sources_any", []):
        if not any(s in cited_sources for s in src_group):
            issues.append(f"None of required source_ids {src_group} were cited.")

    return {
        "golden_ok": len(issues) == 0,
        "alloc_match": alloc_match,
        "anomaly_category": expectation.get("anomaly_category", "general"),
        "capability": expectation.get("capability", "general"),
        "golden_issues": issues,
    }
