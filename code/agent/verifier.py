"""Deterministic invariant and schema verifier for campaign plans."""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Dict, List, Tuple


REQUIRED_TOP_KEYS = (
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def _to_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


_CREATIVE_LIMIT_RE = re.compile(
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


def _is_single_block_question(q_low: str, has_block_projections: bool) -> bool:
    if (
        "at most one complete block" in q_low
        or "reservations are full-budget alternatives. use at most one" in q_low
    ):
        return True
    if not has_block_projections:
        return False
    return any(
        tok in q_low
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


def _has_creative_or_extra_gate(dossier: Dict[str, Any]) -> bool:
    """Return True when the request or active ad_limits encode a creative/slot/approval gate."""
    q = str(dossier["request"]["question"]).lower()
    gate_q = (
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
    if any(w in q for w in gate_q):
        return True
    as_of = str(dossier["request"]["as_of"])
    for lim in dossier.get("ad_limits_visible", []):
        if (lim.get("effective_on") or "") > as_of:
            continue
        rsn = (lim.get("reason") or "").lower()
        if _CREATIVE_LIMIT_RE.search(rsn):
            return True
    return False


def verify_plan(
    plan: Dict[str, Any],
    dossier: Dict[str, Any],
    tool_calls: List[Dict[str, Any]] | None = None,
) -> Tuple[bool, List[str]]:
    """
    Validate a generated campaign plan against output_json.md schema, budget conservation,
    scope/ad caps, secondary limits, and source citation validity.
    Returns (is_valid, list_of_error_messages).
    """
    errors: List[str] = []
    if not isinstance(plan, dict):
        return False, ["Plan must be a JSON object."]

    for k in REQUIRED_TOP_KEYS:
        if k not in plan:
            errors.append(f"Missing required key: {k}")
    if errors:
        return False, errors

    req = dossier["request"]
    budget_usd = float(req["budget_usd"])
    scopes_by_id = {s["scope_id"]: s for s in dossier["scopes"]}
    ads_by_id = dossier.get("ads") or {}
    valid_sources = set(dossier.get("valid_source_ids") or [])
    q_low = str(req["question"]).lower()
    has_block_projections = any(
        d.get("block_projection") is not None for d in dossier.get("delivery_summaries", [])
    )
    is_projected_booking = has_block_projections or any(
        w in q_low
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
    uncertainty_bounds = dossier.get("uncertainty_cohort_bounds")
    is_uncertainty_cohort = uncertainty_bounds is not None or ("worst-case" in q_low and "unresolved" in q_low)

    # 1. Validate allocations_json & budget conservation
    allocs = plan["allocations_json"]
    if not isinstance(allocs, list):
        errors.append("allocations_json must be a JSON array.")
        allocs = []

    unalloc = _to_float(plan["unallocated_budget_usd"])
    if unalloc is None or unalloc < -1e-6:
        errors.append(f"unallocated_budget_usd must be a non-negative number, got {plan['unallocated_budget_usd']!r}.")
        unalloc = 0.0

    total_alloc = 0.0
    scope_spend: Dict[str, float] = {}
    pair_spend: Dict[Tuple[str, str], float] = {}
    seen_pairs: set[Tuple[str, str]] = set()

    for idx, a in enumerate(allocs):
        if not isinstance(a, dict):
            errors.append(f"allocations_json[{idx}] must be an object.")
            continue
        ad_id = a.get("ad_variant_id")
        scope_obj = a.get("scope")
        amt = _to_float(a.get("allocation_usd"))
        if not ad_id or not isinstance(ad_id, str):
            errors.append(f"allocations_json[{idx}] missing valid ad_variant_id.")
            continue
        if not isinstance(scope_obj, dict) or not scope_obj.get("scope_id"):
            errors.append(f"allocations_json[{idx}] missing scope.scope_id.")
            continue
        sid = scope_obj["scope_id"]
        if amt is None or amt <= 0:
            errors.append(f"allocations_json[{idx}] allocation_usd must be > 0, got {a.get('allocation_usd')!r}.")
            continue
        if sid not in scopes_by_id:
            errors.append(f"allocations_json[{idx}] references unknown scope_id {sid}.")
            continue
        if not scopes_by_id[sid].get("eligible"):
            errors.append(f"allocations_json[{idx}] funds ineligible scope_id {sid} (eligible=0).")
        if ads_by_id:
            if ad_id not in ads_by_id:
                errors.append(f"allocations_json[{idx}] references unknown ad_variant_id {ad_id!r}.")
            elif ads_by_id[ad_id].get("ad_source") == "peer":
                errors.append(f"allocations_json[{idx}] cannot allocate budget to peer ad {ad_id!r}.")

        pair = (ad_id, sid)
        if pair in seen_pairs:
            errors.append(f"Duplicate allocation for ({ad_id}, {sid}); combine into a single entry.")
        seen_pairs.add(pair)

        total_alloc += amt
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt
        pair_spend[pair] = pair_spend.get(pair, 0.0) + amt

    if abs((total_alloc + unalloc) - budget_usd) > 0.05:
        errors.append(
            f"Budget mismatch: sum(allocations)={total_alloc:.2f} + unallocated={unalloc:.2f} "
            f"!= request budget_usd={budget_usd:.2f}."
        )

    at_most_one_block = _is_single_block_question(q_low, has_block_projections)
    if at_most_one_block and len(allocs) > 1:
        errors.append(f"Question restricts booking to at most one block/reservation, got {len(allocs)}.")

    # 2. Scope caps
    for sid, spent in scope_spend.items():
        cap = _to_float(scopes_by_id[sid].get("max_spend_usd"))
        if cap is not None and spent > cap + 1e-6:
            errors.append(f"Scope {sid} allocation ${spent:.2f} exceeds scope cap ${cap:.2f}.")

    # 3. Effective ad limits & secondary limit compliance on funded pairs
    summaries_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for ds in dossier.get("delivery_summaries", []):
        pair = (ds["delivery"]["ad_id"], ds["delivery"]["scope_id"])
        summaries_by_pair.setdefault(pair, []).append(ds)
    pair_summary_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {
        (ps["ad_id"], ps["scope_id"]): ps for ps in dossier.get("pair_summaries", [])
    }

    as_of = req["as_of"]
    limits_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for lim in dossier.get("ad_limits_visible", []):
        limits_by_pair.setdefault((lim["ad_id"], lim["scope_id"]), []).append(lim)

    for (ad_id, sid), spent in pair_spend.items():
        lims = limits_by_pair.get((ad_id, sid), [])
        eff = [l for l in lims if (l.get("effective_on") or "") <= as_of]
        active_lim = eff[-1] if eff else None
        if active_lim and active_lim.get("max_spend_usd") is not None:
            ad_cap = float(active_lim["max_spend_usd"])
            if spent > ad_cap + 1e-6:
                errors.append(
                    f"Allocation for ({ad_id}, {sid})=${spent:.2f} exceeds ad limit ${ad_cap:.2f} "
                    f"({active_lim.get('limit_id')}: {active_lim.get('reason')})."
                )
            reason_low = (active_lim.get("reason") or "").lower()
            is_full_only = (
                "indivisible booking" in reason_low
                or "no partial placement" in reason_low
                or "for this reservation only" in reason_low
                or "full $" in reason_low
            )
            if is_full_only and 0 < ad_cap <= budget_usd + 1e-6:
                if abs(spent - ad_cap) > 0.05:
                    errors.append(
                        f"Allocation for ({ad_id}, {sid})=${spent:.2f} must match full indivisible block price ${ad_cap:.2f}."
                    )

        # Primary & secondary compliance from dossier summaries
        pair_dels = summaries_by_pair.get((ad_id, sid), [])
        ps = pair_summary_by_pair.get((ad_id, sid))
        if ps is not None:
            if ps["pooled_primary"]["status"] in ("pending", "unavailable"):
                errors.append(
                    f"Funded ({ad_id}, {sid}) has {ps['pooled_primary']['status']} pooled "
                    f"(pending/unavailable primary outcome) at as_of={as_of}."
                )
            if req["objective"] == "net_value":
                pnv = ps["pooled_primary"].get("value")
                if pnv is not None and float(pnv) <= 0:
                    errors.append(
                        f"Funded ({ad_id}, {sid}) has non-positive pooled net_value={pnv}; leave unprofitable placements unallocated."
                    )
            psec = ps["pooled_secondary"]
            if psec.get("meets_limit") is False:
                errors.append(
                    f"Funded ({ad_id}, {sid}) pooled secondary rate {psec.get('value')}% violates limit "
                    f"({req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%)."
                )
            elif psec.get("status") in ("pending", "unavailable"):
                if not is_projected_booking:
                    if not (
                        is_uncertainty_cohort
                        and uncertainty_bounds is not None
                        and uncertainty_bounds.get("worst_case_meets_limit") is True
                    ):
                        errors.append(
                            f"Funded ({ad_id}, {sid}) has {psec.get('status')} pooled secondary metric at as_of={as_of}."
                        )
        elif pair_dels:
            if all(d["primary"]["status"] in ("pending", "unavailable") for d in pair_dels):
                errors.append(
                    f"Funded ({ad_id}, {sid}) has only pending/unavailable primary outcome at as_of={as_of} "
                    "(cannot fund unconfirmed or zero-outcome deliveries)."
                )

            if req["objective"] == "net_value":
                proj_nvs = [
                    d["block_projection"]["projected_net_value_usd"]
                    for d in pair_dels
                    if d.get("block_projection") and d["block_projection"].get("projected_net_value_usd") is not None
                ]
                if proj_nvs:
                    if all(nv <= 0 for nv in proj_nvs):
                        errors.append(
                            f"Funded ({ad_id}, {sid}) has non-positive projected net_value={proj_nvs}; leave unprofitable reservations unallocated."
                        )
                elif not is_projected_booking:
                    net_vals = [d["primary"]["value"] for d in pair_dels if d["primary"]["value"] is not None]
                    if net_vals and all(nv <= 0 for nv in net_vals):
                        errors.append(
                            f"Funded ({ad_id}, {sid}) has non-positive net_value={net_vals}; leave unprofitable placements unallocated."
                        )

            # Check if ALL deliveries for this pair failed the requested secondary limit
            statuses = [d["requested_secondary"]["status"] for d in pair_dels]
            meets = [d["requested_secondary"]["meets_limit"] for d in pair_dels]
            if any(m is False for m in meets) and not any(m is True for m in meets):
                errors.append(
                    f"Funded ({ad_id}, {sid}) violates secondary metric limit "
                    f"({req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%)."
                )
            elif all(s in ("pending", "unavailable") for s in statuses):
                if is_uncertainty_cohort:
                    if uncertainty_bounds is not None and uncertainty_bounds.get("worst_case_meets_limit") is False:
                        errors.append(
                            f"Funded ({ad_id}, {sid}) worst-case cohort rate "
                            f"{uncertainty_bounds.get('worst_case_rate_pct')}% fails secondary limit "
                            f"({req['secondary_operator']} {req['secondary_limit_pct']}%)."
                        )
                elif not is_projected_booking:
                    errors.append(
                        f"Funded ({ad_id}, {sid}) has only pending/unavailable secondary metric at as_of={as_of}."
                    )

        if pair_dels and "zero live-mode misroutes" in q_low:
            lm_vals = [
                d["all_secondary_metrics"].get("live_mode_misrouting_rate")
                for d in pair_dels
                if d["all_secondary_metrics"].get("live_mode_misrouting_rate") is not None
            ]
            if lm_vals and all(
                (lv.get("numerator") is None or float(lv["numerator"]) > 0) for lv in lm_vals
            ):
                errors.append(
                    f"Funded ({ad_id}, {sid}) does not satisfy required zero live-mode misroutes."
                )

    # 3b. Ensure compliant, eligible placements are funded up to budget/caps under cost_per_outcome / max_confirmed_outcomes
    has_creative_gate = _has_creative_or_extra_gate(dossier)
    if (
        req["objective"] in ("cost_per_outcome", "max_confirmed_outcomes")
        and budget_usd > 0
        and not (at_most_one_block and len(allocs) >= 1)
        and not has_creative_gate
    ):
        compliant_candidates: List[Tuple[str, str, float, float | None]] = []
        for (ad_id, sid), pair_dels in sorted(summaries_by_pair.items()):
            sc = scopes_by_id.get(sid) or {}
            if not sc.get("eligible"):
                continue
            if ads_by_id and (ads_by_id.get(ad_id) or {}).get("ad_source") == "peer":
                continue
            sc_cap = _to_float(sc.get("max_spend_usd"))
            eff_sc_cap = sc_cap if sc_cap is not None else budget_usd
            rem_sc = eff_sc_cap - scope_spend.get(sid, 0.0)

            lims = limits_by_pair.get((ad_id, sid), [])
            eff = [l for l in lims if (l.get("effective_on") or "") <= as_of]
            active_lim = eff[-1] if eff else None
            ad_cap = _to_float(active_lim.get("max_spend_usd")) if active_lim else None
            rem_ad = (ad_cap - pair_spend.get((ad_id, sid), 0.0)) if ad_cap is not None else rem_sc
            rem_cap = min(rem_sc, rem_ad)

            bps = [d["block_projection"] for d in pair_dels if d.get("block_projection")]
            if bps and unalloc > 0.05:
                bp_price = float(bps[0]["block_price_usd"])
                if bp_price > min(unalloc, rem_cap) + 1e-6:
                    continue

            ps = pair_summary_by_pair.get((ad_id, sid))
            if ps is not None:
                p_ok = ps["pooled_primary"]["status"] == "confirmed"
                psec = ps["pooled_secondary"]
                s_ok = (psec.get("meets_limit") is True) or (
                    is_uncertainty_cohort
                    and uncertainty_bounds is not None
                    and uncertainty_bounds.get("worst_case_meets_limit") is True
                    and psec.get("status") == "pending"
                )
                cpo_val = _to_float(ps["pooled_primary"].get("value")) if req["objective"] == "cost_per_outcome" else None
            else:
                p_ok = any(d["primary"]["status"] == "confirmed" for d in pair_dels)
                meets = [d["requested_secondary"]["meets_limit"] for d in pair_dels]
                statuses = [d["requested_secondary"]["status"] for d in pair_dels]
                s_ok = (
                    (any(m is True for m in meets) and not any(m is False for m in meets))
                    or (
                        is_uncertainty_cohort
                        and uncertainty_bounds is not None
                        and uncertainty_bounds.get("worst_case_meets_limit") is True
                        and all(s == "pending" for s in statuses)
                    )
                )
                cpo_vals = [_to_float(d["primary"].get("value")) for d in pair_dels if d["primary"]["status"] == "confirmed"]
                cpo_val = cpo_vals[0] if (req["objective"] == "cost_per_outcome" and len(cpo_vals) == 1) else None

            if s_ok and "zero live-mode misroutes" in q_low:
                lm_vals = [
                    d["all_secondary_metrics"].get("live_mode_misrouting_rate")
                    for d in pair_dels
                    if d["all_secondary_metrics"].get("live_mode_misrouting_rate") is not None
                ]
                if lm_vals and all(
                    (lv.get("numerator") is None or float(lv["numerator"]) > 0) for lv in lm_vals
                ):
                    s_ok = False

            if p_ok and s_ok:
                compliant_candidates.append((ad_id, sid, rem_cap, cpo_val))

        if unalloc > 0.05:
            for ad_id, sid, rem_cap, _ in compliant_candidates:
                if rem_cap > 0.05:
                    max_add = round(min(unalloc, rem_cap), 2)
                    errors.append(
                        f"Unallocated budget ${unalloc:.2f} remains while eligible, compliant placement "
                        f"({ad_id}, {sid}) has ${max_add:.2f} of unused fundable capacity "
                        f"(confirmed primary, meets secondary limit, no active ad-limit or creative blocker). "
                        f"Allocate budget to compliant placements up to caps before leaving budget unallocated."
                    )
                    break

        if (
            req["objective"] == "cost_per_outcome"
            and not has_block_projections
            and "shared cap" not in q_low
            and pair_spend
        ):
            cpo_by_pair = {(aid, sid): cpo for aid, sid, _, cpo in compliant_candidates if cpo is not None}
            funded_cpos = [cpo_by_pair[p] for p in pair_spend if p in cpo_by_pair]
            if funded_cpos:
                worst_funded_cpo = max(funded_cpos)
                for aid, sid, rem_cap, cpo_val in compliant_candidates:
                    if rem_cap > 0.05 and cpo_val is not None and cpo_val < worst_funded_cpo - 1e-4:
                        errors.append(
                            f"Suboptimal cost_per_outcome allocation: eligible compliant ({aid}, {sid}) "
                            f"at ${cpo_val:.2f}/outcome has ${rem_cap:.2f} unused capacity while a costlier "
                            f"placement (${worst_funded_cpo:.2f}/outcome) was funded."
                        )
                        break

    # 4. decision_metrics_json structure and consistency against dossier
    dmetrics = plan["decision_metrics_json"]
    if not isinstance(dmetrics, list):
        errors.append("decision_metrics_json must be a JSON array.")
    else:
        for idx, dm in enumerate(dmetrics):
            if not isinstance(dm, dict):
                errors.append(f"decision_metrics_json[{idx}] must be an object.")
                continue
            for req_field in ("ad_variant_id", "scope", "primary", "secondary"):
                if req_field not in dm:
                    errors.append(f"decision_metrics_json[{idx}] missing {req_field}.")
            if isinstance(dm.get("secondary"), dict):
                sec = dm["secondary"]
                for sf in ("name", "value", "unit", "status", "operator", "limit", "meets_limit"):
                    if sf not in sec:
                        errors.append(f"decision_metrics_json[{idx}].secondary missing {sf}.")

            aid = dm.get("ad_variant_id")
            sid = (dm.get("scope") or {}).get("scope_id") if isinstance(dm.get("scope"), dict) else None
            pair_dels = summaries_by_pair.get((aid, sid), [])
            ps = pair_summary_by_pair.get((aid, sid))
            prim = dm.get("primary") if isinstance(dm.get("primary"), dict) else {}
            sec = dm.get("secondary") if isinstance(dm.get("secondary"), dict) else {}

            if req["objective"] == "net_value" and (aid, sid) in pair_spend:
                pv_check = _to_float(prim.get("value"))
                if pv_check is not None and pv_check <= 0:
                    errors.append(
                        f"Funded ({aid}, {sid}) reports non-positive net_value={pv_check} in decision_metrics_json."
                    )

            if len(pair_dels) == 1:
                pt = pair_dels[0]
                p_val = _to_float(prim.get("value"))
                p_status = prim.get("status")
                if p_status == "confirmed" and pt["primary"]["status"] in ("pending", "unavailable"):
                    if pt["qualifying_outcomes"] == 0 and req["objective"] == "cost_per_outcome" and p_val is not None:
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid}, {sid}) has 0 outcomes; cost_per_outcome must be null with status='unavailable'."
                        )
                    else:
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid}, {sid}) marks primary status='confirmed', "
                            f"but at as_of={as_of} it is {pt['primary']['status']}."
                        )
                elif p_status == "confirmed" and pt.get("block_projection") is not None:
                    bp = pt["block_projection"]
                    if (
                        p_val is not None
                        and (
                            (bp.get("projected_whole_outcomes") is not None and abs(p_val - float(bp["projected_whole_outcomes"])) < 0.15 and pt["primary"]["value"] != bp["projected_whole_outcomes"])
                            or (bp.get("projected_net_value_usd") is not None and abs(p_val - float(bp["projected_net_value_usd"])) < 0.15)
                        )
                    ):
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid}, {sid}) reports forecasted block value {p_val} with status='confirmed' "
                            "(must use status='projected' for block/reservation forecasts)."
                        )
                elif (
                    p_status == "confirmed"
                    and pt["primary"]["status"] == "confirmed"
                    and pt["primary"]["value"] is not None
                    and p_val is not None
                    and abs(p_val - float(pt["primary"]["value"])) > 0.15
                ):
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) primary.value={p_val} != historical {pt['primary']['value']} "
                        "(use status='projected' for block/reservation forecasts)."
                    )

                s_val = _to_float(sec.get("value"))
                s_status = sec.get("status")
                exp_sec = pt["requested_secondary"]
                if s_status == "confirmed" and exp_sec["status"] in ("pending", "unavailable"):
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) marks secondary status='confirmed', "
                        f"but at as_of={as_of} it is {exp_sec['status']}."
                    )
                elif (
                    s_status == "confirmed"
                    and s_val is not None
                    and exp_sec["value"] is not None
                    and abs(s_val - float(exp_sec["value"])) > 0.15
                ):
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) secondary.value={s_val} != dossier {exp_sec['value']}."
                    )
            elif ps is not None:
                p_val = _to_float(prim.get("value"))
                p_status = prim.get("status")
                pp = ps["pooled_primary"]
                if p_status == "confirmed" and pp["status"] in ("pending", "unavailable"):
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) marks pooled primary status='confirmed', "
                        f"but at as_of={as_of} it is {pp['status']}."
                    )
                elif (
                    p_status == "confirmed"
                    and pp["status"] == "confirmed"
                    and pp["value"] is not None
                    and p_val is not None
                ):
                    dm_spend = _to_float(dm.get("spend_usd"))
                    # Check pooled match if spend is pooled (or absent and not matching an individual delivery)
                    indiv_vals = {
                        float(d["primary"]["value"])
                        for d in pair_dels
                        if d["primary"]["value"] is not None
                    }
                    if (
                        (dm_spend is not None and abs(dm_spend - float(ps["total_spend_usd"])) < 0.15)
                        or (dm_spend is None and all(abs(p_val - iv) > 0.15 for iv in indiv_vals))
                    ):
                        if abs(p_val - float(pp["value"])) > 0.15:
                            errors.append(
                                f"decision_metrics_json[{idx}] ({aid}, {sid}) pooled primary.value={p_val} != dossier pooled {pp['value']}."
                            )

                s_val = _to_float(sec.get("value"))
                s_status = sec.get("status")
                psec = ps["pooled_secondary"]
                if s_status == "confirmed" and psec["status"] in ("pending", "unavailable"):
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) marks secondary status='confirmed', "
                        f"but pooled status at as_of={as_of} is {psec['status']}."
                    )
                elif (
                    s_status == "confirmed"
                    and s_val is not None
                    and psec.get("value") is not None
                ):
                    indiv_svals = {
                        float(d["requested_secondary"]["value"])
                        for d in pair_dels
                        if d["requested_secondary"]["value"] is not None
                    }
                    if all(abs(s_val - isv) > 0.15 for isv in indiv_svals) and abs(s_val - float(psec["value"])) > 0.15:
                        errors.append(
                            f"decision_metrics_json[{idx}] ({aid}, {sid}) pooled secondary.value={s_val} != dossier pooled {psec['value']}."
                        )

            if sec.get("status") == "confirmed" and _to_float(sec.get("value")) is not None and _to_float(sec.get("limit")) is not None:
                sv = float(sec["value"])
                limv = float(sec["limit"])
                op = sec.get("operator")
                exp_meets = None
                if op == "<=":
                    exp_meets = sv <= limv + 1e-9
                elif op == ">=":
                    exp_meets = sv >= limv - 1e-9
                elif op == "<":
                    exp_meets = sv < limv - 1e-9
                elif op == ">":
                    exp_meets = sv > limv + 1e-9
                if exp_meets is not None and sec.get("meets_limit") is not None and bool(sec["meets_limit"]) != exp_meets:
                    errors.append(
                        f"decision_metrics_json[{idx}] ({aid}, {sid}) secondary.meets_limit={sec['meets_limit']} "
                        f"contradicts {sv} {op} {limv}."
                    )

            if is_uncertainty_cohort and (aid, sid) in pair_spend and sec.get("meets_limit") is False:
                errors.append(
                    f"Funded ({aid}, {sid}) fails worst-case cohort secondary limit in decision_metrics_json."
                )

    # 5. creative_recommendations_json
    crecs = plan["creative_recommendations_json"]
    if not isinstance(crecs, list):
        errors.append("creative_recommendations_json must be a JSON array.")
    else:
        for idx, cr in enumerate(crecs):
            if not isinstance(cr, dict):
                errors.append(f"creative_recommendations_json[{idx}] must be an object.")
                continue
            for cf in ("ad_variant_id", "element", "proposed_change"):
                if cf not in cr:
                    errors.append(f"creative_recommendations_json[{idx}] missing {cf}.")
            if cr.get("source_id") and cr["source_id"] not in valid_sources:
                errors.append(
                    f"creative_recommendations_json[{idx}] cites unknown source_id {cr['source_id']!r}."
                )

    # 6. comparisons_json
    comps = plan["comparisons_json"]
    analyzed_comp_ids: set[str] = set()
    if not isinstance(comps, list):
        errors.append("comparisons_json must be a JSON array.")
    else:
        for idx, cp in enumerate(comps):
            if not isinstance(cp, dict):
                errors.append(f"comparisons_json[{idx}] must be an object.")
                continue
            status = cp.get("status")
            if status not in ("analyzed", "proposed"):
                errors.append(f"comparisons_json[{idx}].status must be 'analyzed' or 'proposed', got {status!r}.")
            for lf in ("arms", "varied", "held_fixed"):
                if not isinstance(cp.get(lf), list):
                    errors.append(f"comparisons_json[{idx}].{lf} must be a list of strings.")
            if status == "analyzed":
                if not cp.get("finding"):
                    errors.append(f"comparisons_json[{idx}] (analyzed) missing finding.")
                cid = cp.get("comparison_id")
                if cid:
                    if cid not in valid_sources:
                        errors.append(f"comparisons_json[{idx}] references unknown comparison_id {cid!r}.")
                    else:
                        analyzed_comp_ids.add(cid)
            elif status == "proposed":
                if cp.get("comparison_id") is not None:
                    errors.append(f"comparisons_json[{idx}] (proposed) must have comparison_id=null.")
                if not cp.get("decision_rule"):
                    errors.append(f"comparisons_json[{idx}] (proposed) missing decision_rule.")
                est_cost = _to_float(cp.get("estimated_cost_usd"))
                avail_test = _to_float(cp.get("available_for_test_usd"))
                if est_cost is not None:
                    if avail_test is None:
                        errors.append(
                            f"comparisons_json[{idx}] (proposed) includes estimated_cost_usd={est_cost} and must "
                            f"include available_for_test_usd equal to unallocated_budget_usd ({unalloc})."
                        )
                    if cp.get("fits_budget") is None:
                        errors.append(
                            f"comparisons_json[{idx}] (proposed) includes estimated_cost_usd={est_cost} and must "
                            f"include fits_budget."
                        )
                if avail_test is not None and abs(avail_test - unalloc) > 0.05:
                    errors.append(
                        f"comparisons_json[{idx}] available_for_test_usd ({avail_test}) must equal "
                        f"unallocated_budget_usd ({unalloc})."
                    )
                if cp.get("fits_budget") is not None and est_cost is not None:
                    eff_avail = avail_test if avail_test is not None else unalloc
                    exp_fit = eff_avail >= est_cost - 1e-6
                    if bool(cp["fits_budget"]) != exp_fit:
                        errors.append(
                            f"comparisons_json[{idx}] fits_budget={cp['fits_budget']} contradicts "
                            f"available_for_test_usd={eff_avail} vs estimated_cost_usd={est_cost}."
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
                            errors.append(
                                f"comparisons_json[{idx}] fits_deadline={cp['fits_deadline']} contradicts "
                                f"{s_dt.isoformat()} + {d_days} + {r_days} days = {(s_dt + timedelta(days=d_days + r_days)).isoformat()} vs {dl_dt.isoformat()}."
                            )
                    except (TypeError, ValueError):
                        pass

                # Cross-check against compute_test_feasibility_and_math tool results if called
                if tool_calls:
                    math_calls = [
                        tc.get("result") or {}
                        for tc in tool_calls
                        if tc.get("tool") == "compute_test_feasibility_and_math"
                    ]
                    dl_vals = {
                        bool(mc["fits_deadline"])
                        for mc in math_calls
                        if mc.get("fits_deadline") is not None
                    }
                    if len(dl_vals) == 1:
                        exp_dl = next(iter(dl_vals))
                        if cp.get("fits_deadline") is None:
                            errors.append(
                                f"comparisons_json[{idx}] (proposed) must include fits_deadline={exp_dl} "
                                "computed by compute_test_feasibility_and_math."
                            )
                        elif bool(cp["fits_deadline"]) != exp_dl:
                            errors.append(
                                f"comparisons_json[{idx}] fits_deadline={cp['fits_deadline']} contradicts "
                                f"computed tool result fits_deadline={exp_dl}."
                            )
                    cost_vals = {
                        round(float(mc["estimated_cost_usd"]), 2)
                        for mc in math_calls
                        if mc.get("estimated_cost_usd") is not None
                    }
                    proposed_count = sum(1 for c in comps if isinstance(c, dict) and c.get("status") == "proposed")
                    if len(cost_vals) == 1:
                        exp_cost = next(iter(cost_vals))
                        if est_cost is None and proposed_count == 1:
                            errors.append(
                                f"comparisons_json[{idx}] (proposed) must include estimated_cost_usd={exp_cost}, "
                                f"available_for_test_usd={unalloc}, and fits_budget computed by compute_test_feasibility_and_math."
                            )
                        elif est_cost is not None and abs(est_cost - exp_cost) > 0.05:
                            errors.append(
                                f"comparisons_json[{idx}] estimated_cost_usd={est_cost} contradicts "
                                f"computed tool result {exp_cost}."
                            )

    for ab in dossier.get("ab_tests", []):
        ab_id = ab.get("comparison_id")
        if ab_id and ab_id not in analyzed_comp_ids:
            errors.append(
                f"Completed A/B test {ab_id!r} visible at as_of={as_of} must be included in comparisons_json with status='analyzed'."
            )

    # 7. evidence_refs_json & source_id validity
    erefs = plan["evidence_refs_json"]
    if not isinstance(erefs, list) or len(erefs) == 0:
        errors.append("evidence_refs_json must be a non-empty JSON array citing retrieved source_ids.")
    else:
        for idx, er in enumerate(erefs):
            if not isinstance(er, dict) or not er.get("source_id") or not er.get("detail"):
                errors.append(f"evidence_refs_json[{idx}] must have source_id and detail.")
                continue
            if er["source_id"] not in valid_sources:
                errors.append(
                    f"evidence_refs_json[{idx}] cites invalid/post-cutoff source_id {er['source_id']!r}."
                )

    # 8. rationale
    if not isinstance(plan["rationale"], str) or not plan["rationale"].strip():
        errors.append("rationale must be a non-empty string.")

    return len(errors) == 0, errors


def compact_json(obj: Any) -> str:
    """Serialize to compact single-line UTF-8 JSON without spaces after separators."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
