"""Structured evidence retrieval tools and metric computations with as_of cutoff."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .db import DatasetRepository


_WORD_NUMS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def _parse_int_token(tok: str) -> Optional[int]:
    t = tok.strip().lower()
    if t in _WORD_NUMS:
        return _WORD_NUMS[t]
    try:
        return int(t)
    except ValueError:
        return None


def parse_uncertainty_cohort(
    question: str,
    sec_op: str,
    sec_limit: Optional[float],
) -> Optional[Dict[str, Any]]:
    """Parse worst-case / best-case cohort bounds when the request states unresolved items."""
    q_low = question.lower()
    if "worst-case" not in q_low or "unresolved" not in q_low:
        return None
    m_den = re.search(r"denominator\s+(?:stays|is|=)\s*(\d+)", q_low)
    if not m_den:
        m_den = re.search(r"fixed\s+(\d+)[-\s]\w+\s+cohort", q_low)
    m_unres = re.search(r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:are\s+)?unresolved\b", q_low)
    m_obs = re.search(
        r"records?\s+(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s+\w*\s*(?:misroutes?|events?|failures?|cancellations?|returns?)\s+among",
        q_low,
    )
    if not (m_den and m_unres and m_obs):
        return None
    den = int(m_den.group(1))
    unres = _parse_int_token(m_unres.group(1))
    obs = _parse_int_token(m_obs.group(1))
    if den <= 0 or unres is None or obs is None:
        return None
    best_eval = evaluate_secondary_limit(obs, den, sec_op, sec_limit)
    worst_eval = evaluate_secondary_limit(obs + unres, den, sec_op, sec_limit)
    return {
        "observed_events": obs,
        "unresolved_items": unres,
        "denominator": den,
        "best_case_rate_pct": best_eval["value"],
        "worst_case_rate_pct": worst_eval["value"],
        "worst_case_meets_limit": worst_eval["meets_limit"],
    }


def _extract_per_ad_contributions(
    question: str, visible_limits: List[Dict[str, Any]], as_of: str
) -> Dict[str, float]:
    """Extract per-ad signed contribution USD when omitted from CSV outcome_value_usd."""
    contrib: Dict[str, float] = {}
    for m in re.finditer(
        r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s*)?for\s+(ad_\d+)",
        question,
        flags=re.IGNORECASE,
    ):
        contrib[m.group(2)] = float(m.group(1))
    for lim in visible_limits:
        if (lim.get("effective_on") or "") > as_of:
            continue
        reason = lim.get("reason") or ""
        m = re.search(
            r"contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying",
            reason,
            flags=re.IGNORECASE,
        )
        if m:
            contrib[lim["ad_id"]] = float(m.group(1))
    return contrib


def _is_full_block_limit(lim: Optional[Dict[str, Any]]) -> bool:
    if not lim or lim.get("max_spend_usd") is None or float(lim["max_spend_usd"]) <= 0:
        return False
    r = (lim.get("reason") or "").lower()
    return any(
        tok in r
        for tok in (
            "indivisible booking",
            "no partial placement",
            "for this reservation only",
            "full $",
        )
    )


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
    The latest published snapshot by reported_on governs (even if a newer re-audit is pending).
    If two snapshots share the same reported_on, prefer a settled row over pending.
    """
    ordered = sorted(
        snapshots,
        key=lambda r: (
            r.get("reported_on") or "",
            0 if r.get("numerator") is None else 1,
            r.get("report_id") or "",
        ),
    )
    if not ordered:
        return None, []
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
        """Fetch a specific delivery_id (e.g. peer or historical delivery_XXXX) and its related reports."""
        rows = self.repo.query(
            "delivery_report",
            "SELECT * FROM delivery_report WHERE delivery_id = ?",
            (delivery_id,),
        )
        if not rows:
            return {"found": False, "delivery_id": delivery_id}
        d = rows[0]
        if as_of and (d.get("delivery_date") or "") > as_of:
            return {
                "found": False,
                "delivery_id": delivery_id,
                "reason": f"Delivery date {d.get('delivery_date')} is after cutoff as_of={as_of}.",
            }
        scopes = self.repo.query(
            "case_scopes", "SELECT * FROM case_scopes WHERE scope_id = ?", (d["scope_id"],)
        )
        ads = self.get_ads_by_ids([d["ad_id"]])
        outcomes = self.get_outcome_reports([delivery_id], as_of) if as_of else self.get_outcome_reports([delivery_id], "9999-12-31")
        secondaries = self.get_secondary_reports([delivery_id], as_of) if as_of else self.get_secondary_reports([delivery_id], "9999-12-31")
        segments = self.get_video_segments([delivery_id], as_of)

        out_stage = [r for r in outcomes["visible"] if r.get("stage") == "outcome"]
        active_out, _ = select_active_outcome_snapshot(out_stage)
        q_out = active_out["count"] if active_out else None
        spend = float(d["spend_usd"])
        cpo = round(spend / float(q_out), 2) if (q_out is not None and q_out > 0) else None

        sec_by_m: Dict[str, List[Dict[str, Any]]] = {}
        for sr in secondaries["visible"]:
            sec_by_m.setdefault(sr["metric"], []).append(sr)
        sec_summaries: Dict[str, Any] = {}
        for m_name, snaps in sec_by_m.items():
            active_sec, _ = select_active_secondary_snapshot(snaps)
            ev = evaluate_secondary_limit(
                active_sec.get("numerator") if active_sec else None,
                active_sec.get("denominator") if active_sec else None,
                None,
                None,
            )
            sec_summaries[m_name] = {
                "value": ev["value"],
                "status": ev["status"],
                "numerator": active_sec.get("numerator") if active_sec else None,
                "denominator": active_sec.get("denominator") if active_sec else None,
                "window_days": active_sec.get("window_days") if active_sec else None,
                "reported_on": active_sec.get("reported_on") if active_sec else None,
                "report_id": active_sec.get("report_id") if active_sec else None,
            }

        return {
            "found": True,
            "delivery": d,
            "scope": scopes[0] if scopes else None,
            "ad": ads[0] if ads else None,
            "spend_usd": spend,
            "qualifying_outcomes": q_out,
            "cost_per_outcome": cpo,
            "active_outcome_report": active_out,
            "secondary_summaries": sec_summaries,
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

        # Check explicit delivery_XXXX / del_XXXX mentions in question + peer deliveries
        referenced_deliveries: List[Dict[str, Any]] = []
        explicit_del_ids = sorted(set(re.findall(r"\b[a-zA-Z0-9_-]*del(?:ivery)?_\d+\b", question)))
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
        per_ad_contrib = _extract_per_ad_contributions(question, visible_limits, as_of)
        uncertainty_bounds = parse_uncertainty_cohort(question, sec_op, sec_limit)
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

            # Effective ad limits for (scope_id, ad_id): ONLY effective_on <= as_of
            lims = limits_by_scope_ad.get((sid, aid), [])
            effective_lims = [l for l in lims if (l.get("effective_on") or "") <= as_of]
            future_eff_lims = [l for l in lims if (l.get("effective_on") or "") > as_of]
            latest_lim = effective_lims[-1] if effective_lims else None

            eff_unit_val = outcome_value_usd if outcome_value_usd is not None else per_ad_contrib.get(aid)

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
                    if eff_unit_val is not None:
                        primary_val = round(
                            float(q_outcomes) * (eff_unit_val - incentive_cost_usd) - spend,
                            2,
                        )
                    else:
                        primary_val = None

            block_projection: Optional[Dict[str, Any]] = None
            if _is_full_block_limit(latest_lim) and q_outcomes is not None and spend > 0:
                bp = float(latest_lim["max_spend_usd"])  # type: ignore[index]
                proj_out = math.floor(bp * float(q_outcomes) / spend)
                proj_nv = (
                    round(float(proj_out) * (eff_unit_val - incentive_cost_usd) - bp, 2)
                    if (objective == "net_value" and eff_unit_val is not None)
                    else None
                )
                block_projection = {
                    "block_price_usd": bp,
                    "projected_whole_outcomes": proj_out,
                    "projected_net_value_usd": proj_nv,
                    "status": "projected",
                }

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
                    "numerator": active_sec.get("numerator") if active_sec else None,
                    "denominator": active_sec.get("denominator") if active_sec else None,
                    "window_days": active_sec.get("window_days") if active_sec else None,
                }

            requested_sec = del_sec_metrics.get(sec_metric)
            if requested_sec is None:
                requested_sec = {
                    "active_report": None,
                    "all_visible_reports": [],
                    "value": None,
                    "status": "unavailable",
                    "meets_limit": None,
                    "numerator": None,
                    "denominator": None,
                    "window_days": None,
                }

            enriched_segs: List[Dict[str, Any]] = []
            for seg in segs_by_del.get(did, []):
                s_ms = int(seg["segment_start_ms"])
                e_ms = int(seg["segment_end_ms"])
                starts = int(seg["playbacks_at_start"])
                cta_clicks = seg.get("cta_clicks")

                def _fmt_ms(ms: int) -> str:
                    sec_total = ms / 1000.0
                    mm = int(sec_total // 60)
                    ss = sec_total - mm * 60
                    if abs(ss - round(ss)) < 1e-6:
                        return f"{mm:02d}:{int(round(ss)):02d}"
                    return f"{mm:02d}:{ss:04.1f}"

                enriched_segs.append(
                    {
                        **seg,
                        "timestamp_range": f"{_fmt_ms(s_ms)}-{_fmt_ms(e_ms)}",
                        "cta_clicks_per_100_starts": (
                            round(100.0 * float(cta_clicks) / float(starts), 2)
                            if (cta_clicks is not None and starts > 0)
                            else None
                        ),
                    }
                )

            impr = int(d.get("impressions") or 0)
            clicks = int(d.get("clicks") or 0)
            delivery_summaries.append(
                {
                    "delivery": d,
                    "scope_eligible": bool(scope_info.get("eligible")),
                    "scope_region": scope_info.get("region"),
                    "scope_audience": scope_info.get("audience"),
                    "scope_language": scope_info.get("language"),
                    "scope_max_spend_usd": scope_info.get("max_spend_usd"),
                    "ctr_pct": round(100.0 * clicks / impr, 2) if impr > 0 else None,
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
                    "block_projection": block_projection,
                    "requested_secondary": requested_sec,
                    "all_secondary_metrics": del_sec_metrics,
                    "ad_limits_visible": lims,
                    "latest_effective_ad_limit": latest_lim,
                    "ad_limits_not_yet_effective": future_eff_lims,
                    "video_segments": enriched_segs,
                }
            )

        # Build pooled summaries for (ad_id, scope_id) pairs with >=2 deliveries
        ds_by_del_id = {ds["delivery"]["delivery_id"]: ds for ds in delivery_summaries}
        by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for ds in delivery_summaries:
            by_pair.setdefault((ds["delivery"]["ad_id"], ds["delivery"]["scope_id"]), []).append(ds)

        pair_summaries: List[Dict[str, Any]] = []
        for (aid, sid), p_list in sorted(by_pair.items()):
            if len(p_list) < 2:
                continue
            tot_spend = round(sum(x["spend_usd"] for x in p_list), 2)
            all_confirmed_out = all(x["qualifying_outcomes"] is not None for x in p_list)
            tot_out = sum(int(x["qualifying_outcomes"]) for x in p_list) if all_confirmed_out else None
            pooled_cpo = round(tot_spend / float(tot_out), 2) if (tot_out is not None and tot_out > 0) else None
            pooled_prim_status = (
                "pending"
                if any(x["primary"]["status"] == "pending" for x in p_list)
                else ("unavailable" if not all_confirmed_out else "confirmed")
            )
            pooled_prim_val: Optional[float] = None
            if all_confirmed_out and tot_out is not None:
                if objective == "cost_per_outcome":
                    if tot_out > 0:
                        pooled_prim_val = pooled_cpo
                    else:
                        pooled_prim_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    pooled_prim_val = int(tot_out)
                elif objective == "net_value":
                    uv = outcome_value_usd if outcome_value_usd is not None else per_ad_contrib.get(aid)
                    if uv is not None:
                        pooled_prim_val = round(float(tot_out) * (uv - incentive_cost_usd) - tot_spend, 2)
            all_sec_ok = all(
                x["requested_secondary"]["status"] == "confirmed"
                and x["requested_secondary"]["numerator"] is not None
                and x["requested_secondary"]["denominator"] is not None
                for x in p_list
            )
            if all_sec_ok:
                tot_num = sum(int(x["requested_secondary"]["numerator"]) for x in p_list)
                tot_den = sum(int(x["requested_secondary"]["denominator"]) for x in p_list)
                pooled_sec = {
                    **evaluate_secondary_limit(tot_num, tot_den, sec_op, sec_limit),
                    "numerator": tot_num,
                    "denominator": tot_den,
                }
            else:
                st = (
                    "unavailable"
                    if any(x["requested_secondary"]["status"] == "unavailable" for x in p_list)
                    else "pending"
                )
                pooled_sec = {"value": None, "status": st, "meets_limit": None}
            pair_summaries.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "delivery_ids": [x["delivery"]["delivery_id"] for x in p_list],
                    "total_spend_usd": tot_spend,
                    "total_qualifying_outcomes": tot_out,
                    "pooled_cost_per_outcome": pooled_cpo,
                    "pooled_primary": {
                        "name": objective,
                        "value": pooled_prim_val,
                        "unit": "USD" if objective in ("cost_per_outcome", "net_value") else "count",
                        "status": pooled_prim_status,
                    },
                    "pooled_secondary": pooled_sec,
                }
            )

        # Enrich ab_tests with per-arm delivery summaries & pooled arm summaries
        enriched_ab_tests: List[Dict[str, Any]] = []
        for ab in ab_tests:
            arm_groups: Dict[str, List[Dict[str, Any]]] = {}
            enriched_arms: List[Dict[str, Any]] = []
            for arm in ab["arms"]:
                did = arm["delivery_id"]
                ds = ds_by_del_id.get(did)
                if ds is not None:
                    d_info = {
                        "ad_id": ds["delivery"]["ad_id"],
                        "scope_id": ds["delivery"]["scope_id"],
                        "scope_eligible": ds["scope_eligible"],
                        "scope_region": ds["scope_region"],
                        "scope_audience": ds["scope_audience"],
                        "scope_language": ds["scope_language"],
                        "spend_usd": ds["spend_usd"],
                        "qualifying_outcomes": ds["qualifying_outcomes"],
                        "primary": ds["primary"],
                        "requested_secondary": {
                            "value": ds["requested_secondary"]["value"],
                            "status": ds["requested_secondary"]["status"],
                            "meets_limit": ds["requested_secondary"]["meets_limit"],
                            "numerator": ds["requested_secondary"]["numerator"],
                            "denominator": ds["requested_secondary"]["denominator"],
                        },
                    }
                else:
                    ref = self.lookup_delivery(did, as_of=as_of)
                    sc = ref.get("scope") or {}
                    ref_ad_id = (ref.get("delivery") or {}).get("ad_id")
                    ref_spend = ref.get("spend_usd")
                    ref_out = ref.get("qualifying_outcomes")
                    ref_active_out = ref.get("active_outcome_report")
                    ref_prim_status = "unavailable"
                    ref_prim_val: Optional[float] = None
                    if ref_active_out is not None and ref_out is None:
                        ref_prim_status = "pending"
                    elif ref_out is not None:
                        ref_prim_status = "confirmed"
                        if objective == "cost_per_outcome":
                            if ref_out > 0:
                                ref_prim_val = ref.get("cost_per_outcome")
                            else:
                                ref_prim_status = "unavailable"
                        elif objective == "max_confirmed_outcomes":
                            ref_prim_val = int(ref_out)
                        elif objective == "net_value" and ref_spend is not None:
                            eff_uv = outcome_value_usd if outcome_value_usd is not None else per_ad_contrib.get(ref_ad_id or "")
                            if eff_uv is not None:
                                ref_prim_val = round(
                                    float(ref_out) * (eff_uv - incentive_cost_usd) - float(ref_spend),
                                    2,
                                )
                    sec_sum = (ref.get("secondary_summaries") or {}).get(sec_metric, {})
                    sec_eval = evaluate_secondary_limit(
                        sec_sum.get("numerator"), sec_sum.get("denominator"), sec_op, sec_limit
                    )
                    d_info = {
                        "ad_id": ref_ad_id,
                        "scope_id": sc.get("scope_id"),
                        "scope_eligible": bool(sc.get("eligible")),
                        "scope_region": sc.get("region"),
                        "scope_audience": sc.get("audience"),
                        "scope_language": sc.get("language"),
                        "spend_usd": ref_spend,
                        "qualifying_outcomes": ref_out,
                        "primary": {
                            "name": objective,
                            "value": ref_prim_val,
                            "unit": "USD" if objective in ("cost_per_outcome", "net_value") else "count",
                            "status": ref_prim_status,
                        },
                        "requested_secondary": {
                            "value": sec_eval["value"],
                            "status": sec_eval["status"],
                            "meets_limit": sec_eval["meets_limit"],
                            "numerator": sec_sum.get("numerator"),
                            "denominator": sec_sum.get("denominator"),
                        },
                    }
                enriched_row = {**arm, "delivery_metrics": d_info}
                enriched_arms.append(enriched_row)
                arm_groups.setdefault(arm["arm_id"], []).append(enriched_row)

            arm_summaries: Dict[str, Any] = {}
            for arm_id, rows_in_arm in sorted(arm_groups.items()):
                d_metrics = [r["delivery_metrics"] for r in rows_in_arm]
                sids = {m["scope_id"] for m in d_metrics}
                all_elig = all(m["scope_eligible"] for m in d_metrics)
                spends = [float(m["spend_usd"]) for m in d_metrics if m["spend_usd"] is not None]
                outs = [m["qualifying_outcomes"] for m in d_metrics]
                tot_sp = round(sum(spends), 2) if len(spends) == len(d_metrics) else None
                tot_out = sum(int(o) for o in outs) if all(o is not None for o in outs) else None
                pooled_cpo = (
                    round(tot_sp / float(tot_out), 2)
                    if (tot_sp is not None and tot_out is not None and tot_out > 0)
                    else None
                )
                sec_ok = all(
                    m["requested_secondary"]["status"] == "confirmed"
                    and m["requested_secondary"]["numerator"] is not None
                    and m["requested_secondary"]["denominator"] is not None
                    for m in d_metrics
                )
                if sec_ok:
                    t_num = sum(int(m["requested_secondary"]["numerator"]) for m in d_metrics)
                    t_den = sum(int(m["requested_secondary"]["denominator"]) for m in d_metrics)
                    p_sec = {
                        **evaluate_secondary_limit(t_num, t_den, sec_op, sec_limit),
                        "numerator": t_num,
                        "denominator": t_den,
                    }
                else:
                    st = (
                        "unavailable"
                        if any(m["requested_secondary"]["status"] == "unavailable" for m in d_metrics)
                        else "pending"
                    )
                    p_sec = {"value": None, "status": st, "meets_limit": None}
                arm_summaries[arm_id] = {
                    "delivery_ids": [r["delivery_id"] for r in rows_in_arm],
                    "ad_ids": sorted({m["ad_id"] for m in d_metrics if m["ad_id"]}),
                    "scope_ids": sorted(sids),
                    "same_scope": len(sids) == 1,
                    "all_deliveries_eligible": all_elig,
                    "total_spend_usd": tot_sp,
                    "total_qualifying_outcomes": tot_out,
                    "pooled_cost_per_outcome": pooled_cpo,
                    "pooled_secondary": p_sec,
                }

            enriched_ab_tests.append(
                {
                    "comparison_id": ab["comparison_id"],
                    "arms": enriched_arms,
                    "arm_summaries": arm_summaries,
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

        annotated_limits = [
            {**lim, "is_effective_at_as_of": (lim.get("effective_on") or "") <= as_of}
            for lim in visible_limits
        ]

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
            "ad_limits_visible": annotated_limits,
            "ad_limits_post_cutoff_count": len(future_limits),
            "delivery_summaries": delivery_summaries,
            "pair_summaries": pair_summaries,
            "uncertainty_cohort_bounds": uncertainty_bounds,
            "ab_tests": enriched_ab_tests,
            "referenced_and_peer_deliveries": referenced_deliveries,
            "post_cutoff_counts": {
                "outcome_reports": len(outcomes_bundle["post_cutoff"]),
                "secondary_reports": len(secondaries_bundle["post_cutoff"]),
                "ad_limits": len(future_limits),
            },
            "valid_source_ids": sorted(valid_source_ids),
        }
