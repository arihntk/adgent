"""Deterministic invariant and schema verifier for campaign plans."""

from __future__ import annotations

import json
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


def verify_plan(plan: Dict[str, Any], dossier: Dict[str, Any]) -> Tuple[bool, List[str]]:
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
    valid_sources = set(dossier.get("valid_source_ids") or [])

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

    as_of = req["as_of"]
    limits_by_pair: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for lim in dossier.get("ad_limits_visible", []):
        limits_by_pair.setdefault((lim["ad_id"], lim["scope_id"]), []).append(lim)

    for (ad_id, sid), spent in pair_spend.items():
        lims = limits_by_pair.get((ad_id, sid), [])
        eff = [l for l in lims if (l.get("effective_on") or "") <= as_of]
        active_lim = eff[-1] if eff else (lims[-1] if lims else None)
        if active_lim and active_lim.get("max_spend_usd") is not None:
            ad_cap = float(active_lim["max_spend_usd"])
            if spent > ad_cap + 1e-6:
                errors.append(
                    f"Allocation for ({ad_id}, {sid})=${spent:.2f} exceeds ad limit ${ad_cap:.2f} "
                    f"({active_lim.get('limit_id')}: {active_lim.get('reason')})."
                )

        # Secondary limit check from dossier summaries
        pair_dels = summaries_by_pair.get((ad_id, sid), [])
        if pair_dels:
            # Check if ALL deliveries for this pair failed the requested secondary limit
            statuses = [d["requested_secondary"]["status"] for d in pair_dels]
            meets = [d["requested_secondary"]["meets_limit"] for d in pair_dels]
            if any(m is False for m in meets) and not any(m is True for m in meets):
                errors.append(
                    f"Funded ({ad_id}, {sid}) violates secondary metric limit "
                    f"({req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%)."
                )
            elif all(s in ("pending", "unavailable") for s in statuses):
                # Allow only when the question specifies fixed booking options / projected counts
                q_low = req["question"].lower()
                if "projected" not in q_low and "fixed" not in q_low and "block" not in q_low:
                    errors.append(
                        f"Funded ({ad_id}, {sid}) has only pending/unavailable secondary metric at as_of={as_of}."
                    )

    # 4. decision_metrics_json structure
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
            if status == "analyzed" and not cp.get("finding"):
                errors.append(f"comparisons_json[{idx}] (analyzed) missing finding.")
            if status == "proposed" and not cp.get("decision_rule"):
                errors.append(f"comparisons_json[{idx}] (proposed) missing decision_rule.")
            if status == "analyzed" and cp.get("comparison_id") and cp["comparison_id"] not in valid_sources:
                errors.append(
                    f"comparisons_json[{idx}] references unknown comparison_id {cp['comparison_id']!r}."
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
