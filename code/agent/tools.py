"""Structured evidence retrieval tools and metric computations with as_of cutoff."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .db import DatasetRepository


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _is_operational_snapshot(row: Dict[str, Any]) -> bool:
    desc = (row.get("measurement_definition") or "").lower()
    return "operational dashboard" in desc or "operational export" in desc


def _is_pending_outcome(row: Dict[str, Any]) -> bool:
    if row.get("count") is None:
        return True
    desc = (row.get("measurement_definition") or "").lower()
    return "still open" in desc and row.get("count") is None


def select_active_outcome_snapshot(
    snapshots: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pick the active outcome snapshot at as_of from rows already filtered by reported_on <= as_of.

    Rule:
    - Keep all visible snapshots sorted by reported_on ascending.
    - Prefer the latest non-operational snapshot with a non-null count (e.g., signed review/reconciliation).
    - If none has a non-null count, fall back to the latest operational non-null snapshot, or latest pending row.
    """
    ordered = sorted(snapshots, key=lambda r: (r.get("reported_on") or "", r.get("report_id") or ""))
    if not ordered:
        return None, []

    non_op_settled = [
        r for r in ordered if not _is_operational_snapshot(r) and not _is_pending_outcome(r)
    ]
    if non_op_settled:
        return non_op_settled[-1], ordered

    op_settled = [r for r in ordered if not _is_pending_outcome(r)]
    if op_settled:
        return op_settled[-1], ordered

    return ordered[-1], ordered


def select_active_secondary_snapshot(
    snapshots: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Pick the active secondary report snapshot at as_of from rows filtered by reported_on <= as_of.
    Prefer settled rows (numerator is not None); otherwise latest pending row.
    """
    ordered = sorted(snapshots, key=lambda r: (r.get("reported_on") or "", r.get("report_id") or ""))
    if not ordered:
        return None, []
    settled = [r for r in ordered if r.get("numerator") is not None]
    if settled:
        return settled[-1], ordered
    return ordered[-1], ordered


def evaluate_secondary_limit(
    numerator: Optional[int],
    denominator: Optional[int],
    operator: Optional[str],
    limit_pct: Optional[float],
) -> Dict[str, Any]:
    """Compute percentage, status, and meets_limit boolean."""
    if numerator is None or denominator is None or denominator == 0:
        return {
            "value": None,
            "status": "pending" if (denominator and denominator > 0 and numerator is None) else "unavailable",
            "meets_limit": None,
        }
    pct = round(100.0 * float(numerator) / float(denominator), 2)
    meets: Optional[bool] = None
    if operator and limit_pct is not None:
        if operator == "<=":
            meets = pct <= float(limit_pct) + 1e-9
        elif operator == ">=":
            meets = pct >= float(limit_pct) - 1e-9
        elif operator == "<":
            meets = pct < float(limit_pct) - 1e-9
        elif operator == ">":
            meets = pct > float(limit_pct) + 1e-9
    return {
        "value": pct,
        "status": "confirmed",
        "meets_limit": meets,
    }


class EvidenceTools:
    """Toolbox for retrieving and analyzing campaign evidence."""

    def __init__(self, repo: DatasetRepository) -> None:
        self.repo = repo

    def get_campaign_brief(self, campaign_id: str) -> Optional[Dict[str, Any]]:
        return self.repo.get_campaign_brief(campaign_id)

    def get_case_scopes(self, case_id: str) -> List[Dict[str, Any]]:
        return self.repo.query(
            "case_scopes",
            "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
            (case_id,),
        )

    def get_ad_limits(
        self, scope_ids: List[str], as_of: str
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return (visible_limits_at_as_of, post_cutoff_limits)."""
        if not scope_ids:
            return [], []
        placeholders = ",".join("?" for _ in scope_ids)
        rows = self.repo.query(
            "ad_limits",
            f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders}) ORDER BY effective_on, reported_on, limit_id",
            tuple(scope_ids),
        )
        visible = [r for r in rows if (r.get("reported_on") or "") <= as_of]
        future = [r for r in rows if (r.get("reported_on") or "") > as_of]
        return visible, future

    def get_campaign_ads(self, campaign_id: str) -> List[Dict[str, Any]]:
        return self.repo.query(
            "ads",
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
            (campaign_id,),
        )

    def get_ads_by_ids(self, ad_ids: List[str]) -> List[Dict[str, Any]]:
        if not ad_ids:
            return []
        unique = sorted(set(ad_ids))
        placeholders = ",".join("?" for _ in unique)
        return self.repo.query(
            "ads",
            f"SELECT * FROM ads WHERE ad_id IN ({placeholders}) ORDER BY ad_id",
            tuple(unique),
        )

    def get_deliveries(self, scope_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        return self.repo.query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE scope_id IN ({placeholders}) AND delivery_date <= ? ORDER BY delivery_date, delivery_id",
            (*scope_ids, as_of),
        )

    def lookup_delivery(self, delivery_id: str, as_of: Optional[str] = None) -> Dict[str, Any]:
        """Fetch a specific delivery_id (e.g. peer benchmark delivery_XXXX) and its related reports."""
        rows = self.repo.query(
            "delivery_report",
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        )
        if not rows:
            return {"found": False, "delivery_id": delivery_id}
        d = rows[0]
        scopes = self.repo.query(
            "case_scopes", "SELECT * FROM case_scopes WHERE scope_id = ?", (d["scope_id"],)
        )
        ads = self.get_ads_by_ids([d["ad_id"]])
        outcomes = self.get_outcome_reports([delivery_id], as_of) if as_of else self.get_outcome_reports([delivery_id], "9999-12-31")
        secondaries = self.get_secondary_reports([delivery_id], as_of) if as_of else self.get_secondary_reports([delivery_id], "9999-12-31")
        segments = self.get_video_segments([delivery_id], as_of)
        return {
            "found": True,
            "delivery": d,
            "scope": scopes[0] if scopes else None,
            "ad": ads[0] if ads else None,
            "outcome_reports": outcomes["visible"],
            "secondary_reports": secondaries["visible"],
            "video_segments": segments,
        }

    def get_outcome_reports(
        self, delivery_ids: List[str], as_of: str
    ) -> Dict[str, List[Dict[str, Any]]]:
        if not delivery_ids:
            return {"visible": [], "post_cutoff": []}
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self.repo.query(
            "outcome_reports",
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id, reported_on, report_id",
            tuple(delivery_ids),
        )
        visible = [r for r in rows if (r.get("reported_on") or "") <= as_of]
        post_cutoff = [r for r in rows if (r.get("reported_on") or "") > as_of]
        return {"visible": visible, "post_cutoff": post_cutoff}

    def get_secondary_reports(
        self, delivery_ids: List[str], as_of: str
    ) -> Dict[str, List[Dict[str, Any]]]:
        if not delivery_ids:
            return {"visible": [], "post_cutoff": []}
        placeholders = ",".join("?" for _ in delivery_ids)
        rows = self.repo.query(
            "secondary_reports",
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id, reported_on, report_id",
            tuple(delivery_ids),
        )
        visible = [r for r in rows if (r.get("reported_on") or "") <= as_of]
        post_cutoff = [r for r in rows if (r.get("reported_on") or "") > as_of]
        return {"visible": visible, "post_cutoff": post_cutoff}

    def get_ab_tests(self, delivery_ids: List[str], as_of: str) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        comp_rows = self.repo.query(
            "ab_tests",
            f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({placeholders}) AND reported_on <= ?",
            (*delivery_ids, as_of),
        )
        comp_ids = [r["comparison_id"] for r in comp_rows]
        if not comp_ids:
            return []
        c_ph = ",".join("?" for _ in comp_ids)
        arms = self.repo.query(
            "ab_tests",
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({c_ph}) AND reported_on <= ? ORDER BY comparison_id, arm_id",
            (*comp_ids, as_of),
        )
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for a in arms:
            grouped.setdefault(a["comparison_id"], []).append(a)
        return [
            {"comparison_id": cid, "arms": arm_list}
            for cid, arm_list in sorted(grouped.items())
        ]

    def get_video_segments(
        self, delivery_ids: List[str], as_of: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not delivery_ids:
            return []
        placeholders = ",".join("?" for _ in delivery_ids)
        if as_of:
            return self.repo.query(
                "video_segment_metrics",
                f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                (*delivery_ids, as_of),
            )
        return self.repo.query(
            "video_segment_metrics",
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({placeholders}) ORDER BY delivery_id, segment_start_ms",
            tuple(delivery_ids),
        )

    def get_peer_deliveries_for_campaign(self, campaign_id: str, as_of: str) -> List[Dict[str, Any]]:
        peer_ads = [a for a in self.get_campaign_ads(campaign_id) if a.get("ad_source") == "peer"]
        if not peer_ads:
            return []
        ad_ids = [a["ad_id"] for a in peer_ads]
        ph = ",".join("?" for _ in ad_ids)
        dels = self.repo.query(
            "delivery_report",
            f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
            (*ad_ids, as_of),
        )
        results = []
        for d in dels:
            results.append(self.lookup_delivery(d["delivery_id"], as_of=as_of))
        return results

    def assemble_case_dossier(self, request_row: Dict[str, Any]) -> Dict[str, Any]:
        """Assemble the complete evidence dossier available at as_of for a single request."""
        case_id = str(request_row["case_id"])
        campaign_id = str(request_row["campaign_id"])
        as_of = str(request_row["as_of"])
        question = str(request_row["question"])
        objective = str(request_row["objective"])
        success_event = str(request_row["success_event"])
        outcome_value_usd = _safe_float(request_row.get("outcome_value_usd"))
        incentive_cost_usd = _safe_float(request_row.get("incentive_cost_usd")) or 0.0
        sec_metric = str(request_row.get("secondary_metric") or "")
        sec_op = str(request_row.get("secondary_operator") or "")
        sec_limit = _safe_float(request_row.get("secondary_limit_pct"))

        brief = self.get_campaign_brief(campaign_id)
        scopes = self.get_case_scopes(case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        scope_by_id = {s["scope_id"]: s for s in scopes}

        visible_limits, future_limits = self.get_ad_limits(scope_ids, as_of)
        deliveries = self.get_deliveries(scope_ids, as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]

        outcomes_bundle = self.get_outcome_reports(delivery_ids, as_of)
        secondaries_bundle = self.get_secondary_reports(delivery_ids, as_of)
        ab_tests = self.get_ab_tests(delivery_ids, as_of)
        video_segments = self.get_video_segments(delivery_ids, as_of)

        # Group reports by delivery_id
        outcomes_by_del_event: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        funnel_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for r in outcomes_bundle["visible"]:
            if r["stage"] == "outcome":
                outcomes_by_del_event.setdefault((r["delivery_id"], r["event"]), []).append(r)
            else:
                funnel_by_del.setdefault(r["delivery_id"], []).append(r)

        secs_by_del_metric: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for r in secondaries_bundle["visible"]:
            secs_by_del_metric.setdefault((r["delivery_id"], r["metric"]), []).append(r)

        limits_by_scope_ad: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for lim in visible_limits:
            limits_by_scope_ad.setdefault((lim["scope_id"], lim["ad_id"]), []).append(lim)

        segs_by_del: Dict[str, List[Dict[str, Any]]] = {}
        for seg in video_segments:
            segs_by_del.setdefault(seg["delivery_id"], []).append(seg)

        # Collect campaign ads + any ad seen in deliveries/limits
        campaign_ads = self.get_campaign_ads(campaign_id)
        seen_ad_ids = {a["ad_id"] for a in campaign_ads}
        for d in deliveries:
            seen_ad_ids.add(d["ad_id"])
        for lim in visible_limits:
            seen_ad_ids.add(lim["ad_id"])
        all_ads = self.get_ads_by_ids(sorted(seen_ad_ids))
        ads_by_id = {a["ad_id"]: a for a in all_ads}

        # Check explicit delivery_XXXX mentions in question + peer deliveries
        referenced_deliveries: List[Dict[str, Any]] = []
        explicit_del_ids = sorted(set(re.findall(r"delivery_\d+", question)))
        in_scope_del_set = set(delivery_ids)
        for did in explicit_del_ids:
            if did not in in_scope_del_set:
                referenced_deliveries.append(self.lookup_delivery(did, as_of=as_of))

        peer_deliveries = self.get_peer_deliveries_for_campaign(campaign_id, as_of)
        # Deduplicate peer deliveries already fetched via explicit_del_ids
        already_ref_ids = {x["delivery"]["delivery_id"] for x in referenced_deliveries if x.get("found")}
        for p in peer_deliveries:
            if p.get("found") and p["delivery"]["delivery_id"] not in already_ref_ids:
                referenced_deliveries.append(p)

        # Compute structured per-delivery summaries
        delivery_summaries: List[Dict[str, Any]] = []
        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            scope_info = scope_by_id.get(sid, {})
            spend = float(d["spend_usd"])

            # Outcome matching request success_event (or fallback to any outcome event on that delivery)
            out_snaps = outcomes_by_del_event.get((did, success_event), [])
            if not out_snaps:
                # Fallback if delivery logged another outcome event
                alt_keys = [k for k in outcomes_by_del_event if k[0] == did]
                for k in alt_keys:
                    out_snaps.extend(outcomes_by_del_event[k])
            active_out, all_out_snaps = select_active_outcome_snapshot(out_snaps)
            q_outcomes = active_out["count"] if active_out else None

            # Primary metric calculation
            primary_val: Optional[float] = None
            primary_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
            primary_status = "unavailable"
            if active_out is not None and q_outcomes is None:
                primary_status = "pending"
            elif q_outcomes is not None:
                primary_status = "confirmed"
                if objective == "cost_per_outcome":
                    if q_outcomes > 0:
                        primary_val = round(spend / float(q_outcomes), 2)
                    else:
                        primary_val = None
                        primary_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    primary_val = int(q_outcomes)
                elif objective == "net_value":
                    if outcome_value_usd is not None:
                        primary_val = round(
                            float(q_outcomes) * (outcome_value_usd - incentive_cost_usd) - spend,
                            2,
                        )
                    else:
                        # Per-ad signed value may be specified in question or ad_limits; compute raw counts
                        primary_val = None

            # Secondary metrics (primary requested + any extra audited metrics on same delivery)
            del_sec_metrics: Dict[str, Any] = {}
            for (d_key, m_name), snaps in secs_by_del_metric.items():
                if d_key != did:
                    continue
                active_sec, all_sec_snaps = select_active_secondary_snapshot(snaps)
                eval_res = evaluate_secondary_limit(
                    active_sec.get("numerator") if active_sec else None,
                    active_sec.get("denominator") if active_sec else None,
                    sec_op if m_name == sec_metric else None,
                    sec_limit if m_name == sec_metric else None,
                )
                del_sec_metrics[m_name] = {
                    "active_report": active_sec,
                    "all_visible_reports": all_sec_snaps,
                    "value": eval_res["value"],
                    "status": eval_res["status"],
                    "meets_limit": eval_res["meets_limit"],
                }

            requested_sec = del_sec_metrics.get(sec_metric)
            if requested_sec is None:
                requested_sec = {
                    "active_report": None,
                    "all_visible_reports": [],
                    "value": None,
                    "status": "unavailable",
                    "meets_limit": None,
                }

            # Effective ad limits for (scope_id, ad_id)
            lims = limits_by_scope_ad.get((sid, aid), [])
            effective_lims = [l for l in lims if (l.get("effective_on") or "") <= as_of]
            latest_lim = effective_lims[-1] if effective_lims else (lims[-1] if lims else None)

            delivery_summaries.append(
                {
                    "delivery": d,
                    "scope_eligible": bool(scope_info.get("eligible")),
                    "scope_region": scope_info.get("region"),
                    "scope_max_spend_usd": scope_info.get("max_spend_usd"),
                    "spend_usd": spend,
                    "qualifying_outcomes": q_outcomes,
                    "active_outcome_report": active_out,
                    "all_visible_outcome_reports": all_out_snaps,
                    "funnel_reports": funnel_by_del.get(did, []),
                    "primary": {
                        "name": objective,
                        "value": primary_val,
                        "unit": primary_unit,
                        "status": primary_status,
                    },
                    "requested_secondary": requested_sec,
                    "all_secondary_metrics": del_sec_metrics,
                    "ad_limits_visible": lims,
                    "latest_effective_ad_limit": latest_lim,
                    "video_segments": segs_by_del.get(did, []),
                }
            )

        # Build valid source IDs for citation verification
        valid_source_ids: Set[str] = {case_id, campaign_id}
        for s in scopes:
            valid_source_ids.add(s["scope_id"])
        for a in all_ads:
            valid_source_ids.add(a["ad_id"])
        for lim in visible_limits:
            valid_source_ids.add(lim["limit_id"])
        for d in deliveries:
            valid_source_ids.add(d["delivery_id"])
        for r in outcomes_bundle["visible"]:
            valid_source_ids.add(r["report_id"])
        for r in secondaries_bundle["visible"]:
            valid_source_ids.add(r["report_id"])
        for ab in ab_tests:
            valid_source_ids.add(ab["comparison_id"])
            for arm in ab["arms"]:
                valid_source_ids.add(arm["arm_id"])
        for seg in video_segments:
            valid_source_ids.add(seg["segment_report_id"])
        for ref in referenced_deliveries:
            if not ref.get("found"):
                continue
            valid_source_ids.add(ref["delivery"]["delivery_id"])
            if ref.get("scope"):
                valid_source_ids.add(ref["scope"]["scope_id"])
            if ref.get("ad"):
                valid_source_ids.add(ref["ad"]["ad_id"])
            for r in ref.get("outcome_reports", []):
                valid_source_ids.add(r["report_id"])
            for r in ref.get("secondary_reports", []):
                valid_source_ids.add(r["report_id"])
            for seg in ref.get("video_segments", []):
                valid_source_ids.add(seg["segment_report_id"])

        return {
            "request": {
                "case_id": case_id,
                "campaign_id": campaign_id,
                "question": question,
                "as_of": as_of,
                "decision_deadline": str(request_row["decision_deadline"]),
                "budget_usd": float(request_row["budget_usd"]),
                "objective": objective,
                "success_event": success_event,
                "outcome_value_usd": outcome_value_usd,
                "incentive_cost_usd": _safe_float(request_row.get("incentive_cost_usd")),
                "secondary_metric": sec_metric,
                "secondary_operator": sec_op,
                "secondary_limit_pct": sec_limit,
            },
            "campaign_brief": brief,
            "scopes": scopes,
            "ads": ads_by_id,
            "ad_limits_visible": visible_limits,
            "ad_limits_post_cutoff_count": len(future_limits),
            "delivery_summaries": delivery_summaries,
            "ab_tests": ab_tests,
            "referenced_and_peer_deliveries": referenced_deliveries,
            "post_cutoff_counts": {
                "outcome_reports": len(outcomes_bundle["post_cutoff"]),
                "secondary_reports": len(secondaries_bundle["post_cutoff"]),
                "ad_limits": len(future_limits),
            },
            "valid_source_ids": sorted(valid_source_ids),
        }
