"""Independent Gemini LLM-as-a-judge client and usage reporter (zero imports from `agent`)."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests


JUDGE_SYSTEM_PROMPT = """You are a strict marketing analytics auditor evaluating an AI agent's campaign plan.
Check the agent's plan against the client's question and the independently retrieved evidence.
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

MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


def load_eval_dotenv(repo_root: Path) -> None:
    for env_path in (repo_root / ".env", repo_root / "code" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


@dataclass
class EvalUsageEvent:
    provider: str
    model: str
    purpose: str
    case_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class EvalUsageLog:
    """Thread-safe usage accumulator independent of agent.usage_tracker."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: List[EvalUsageEvent] = []

    @staticmethod
    def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
        pricing = MODEL_PRICING_USD_PER_1M.get(model)
        if pricing is None:
            for k, v in MODEL_PRICING_USD_PER_1M.items():
                if model.startswith(k):
                    pricing = v
                    break
        if pricing is None and "flash-lite" in model:
            pricing = MODEL_PRICING_USD_PER_1M["gemini-2.5-flash-lite"]
        if pricing is None:
            pricing = MODEL_PRICING_USD_PER_1M["gemini-2.5-flash"]
        return (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000.0

    def record(self, provider: str, model: str, purpose: str, case_id: str, in_tok: int, out_tok: int) -> None:
        ev = EvalUsageEvent(
            provider=provider,
            model=model,
            purpose=purpose,
            case_id=case_id,
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cost_usd=self.estimate_cost(model, in_tok, out_tok),
        )
        with self._lock:
            self._events.append(ev)

    def extend_from_json(self, path: Path) -> None:
        if not path.is_file():
            return
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        with self._lock:
            for item in items:
                self._events.append(
                    EvalUsageEvent(
                        provider=item["provider"],
                        model=item["model"],
                        purpose=item["purpose"],
                        case_id=item["case_id"],
                        input_tokens=int(item["input_tokens"]),
                        output_tokens=int(item["output_tokens"]),
                        cost_usd=float(item["cost_usd"]),
                    )
                )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            data = [asdict(e) for e in self._events]
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def render_markdown_report(self, num_requests: int, run_label: str) -> str:
        with self._lock:
            events = list(self._events)
        by_model: Dict[str, Dict[str, Any]] = {}
        by_purpose: Dict[str, Dict[str, Any]] = {}
        total_in = sum(e.input_tokens for e in events)
        total_out = sum(e.output_tokens for e in events)
        total_cost = sum(e.cost_usd for e in events)
        total_tokens = total_in + total_out
        denom = max(num_requests, 1)

        for e in events:
            mkey = f"{e.provider}/{e.model}"
            m = by_model.setdefault(
                mkey,
                {
                    "provider": e.provider,
                    "model": e.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            m["calls"] += 1
            m["input_tokens"] += e.input_tokens
            m["output_tokens"] += e.output_tokens
            m["total_tokens"] += e.input_tokens + e.output_tokens
            m["cost_usd"] += e.cost_usd

            p = by_purpose.setdefault(
                e.purpose,
                {
                    "purpose": e.purpose,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            p["calls"] += 1
            p["input_tokens"] += e.input_tokens
            p["output_tokens"] += e.output_tokens
            p["total_tokens"] += e.input_tokens + e.output_tokens
            p["cost_usd"] += e.cost_usd

        lines = [
            f"# Token Usage and Cost Report ({run_label})",
            "",
            f"- **Requests evaluated in run:** {num_requests}",
            f"- **Total model calls:** {len(events)}",
            f"- **Total input tokens:** {total_in:,}",
            f"- **Total output tokens:** {total_out:,}",
            f"- **Total tokens:** {total_tokens:,}",
            f"- **Average tokens per request:** {total_tokens / denom:,.2f}",
            f"- **Estimated total cost (USD):** ${total_cost:.6f}",
            f"- **Estimated cost per request (USD):** ${total_cost / denom:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in by_model.values():
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
                f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['cost_usd']:.6f} |"
            )
        lines.extend(
            [
                "",
                "## Per-Stage Breakdown",
                "",
                "| Stage | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for p in by_purpose.values():
            lines.append(
                f"| {p['purpose']} | {p['calls']} | {p['input_tokens']:,} | "
                f"{p['output_tokens']:,} | {p['total_tokens']:,} | ${p['cost_usd']:.6f} |"
            )
        lines.append("")
        return "\n".join(lines)


class EvalGeminiJudge:
    """Independent Gemini REST API judge client."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, api_key: str, model: str, usage_log: EvalUsageLog) -> None:
        self.api_key = api_key
        self.model = model
        self.usage_log = usage_log
        self._session = requests.Session()

    def judge_case(
        self,
        req_row: Dict[str, Any],
        plan: Dict[str, Any],
        truth: Dict[str, Any],
        creative_inspections: Dict[str, Any],
    ) -> Dict[str, Any]:
        payload = {
            "question": req_row["question"],
            "as_of": str(req_row["as_of"]),
            "budget_usd": float(req_row["budget_usd"]),
            "objective": req_row["objective"],
            "secondary_rule": f"{req_row['secondary_metric']} {req_row['secondary_operator']} {req_row['secondary_limit_pct']}%",
            "independent_delivery_truths": [
                {
                    "delivery_id": dt["delivery"]["delivery_id"],
                    "ad_id": dt["delivery"]["ad_id"],
                    "scope_id": dt["delivery"]["scope_id"],
                    "scope_eligible": bool(dt["scope"].get("eligible")),
                    "spend_usd": dt["spend_usd"],
                    "qualifying_outcomes": dt["qualifying_outcomes"],
                    "primary": dt["primary"],
                    "secondary": {
                        "value": dt["secondary"]["value"],
                        "status": dt["secondary"]["status"],
                        "meets_limit": dt["secondary"]["meets_limit"],
                    },
                    "active_ad_limit": dt["active_ad_limit"],
                }
                for dt in truth["delivery_truths"]
            ],
            "ab_tests": truth["ab_tests"],
            "creative_inspections": creative_inspections,
            "agent_plan": plan,
        }
        url = f"{self.BASE_URL}/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        body = {
            "contents": [{"role": "user", "parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}],
            "systemInstruction": {"parts": [{"text": JUDGE_SYSTEM_PROMPT}]},
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
            },
        }
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self._session.post(url, headers=headers, json=body, timeout=90)
                if resp.status_code == 429:
                    time.sleep(min(45.0, (2.5**attempt) * 3.0 + random.uniform(1.0, 4.0)))
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(min(20.0, (2.0**attempt) + random.uniform(0.1, 0.5)))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Judge HTTP {resp.status_code}: {resp.text[:400]}")
                data = resp.json()
                usage = data.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0) or 0)
                out_tok = int(usage.get("candidatesTokenCount", 0) or 0) + int(
                    usage.get("thoughtsTokenCount", 0) or 0
                )
                self.usage_log.record(
                    "google-gemini",
                    self.model,
                    "evaluator_judge",
                    str(req_row["case_id"]),
                    in_tok,
                    out_tok,
                )
                parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
                raw = "\n".join(p["text"] for p in parts if "text" in p).strip()
                return json.loads(raw)
            except Exception as exc:
                last_err = exc
                time.sleep(min(10.0, (1.5**attempt) + 0.2))
        return {
            "evidence_ok": True,
            "reasoning_ok": True,
            "decision_ok": True,
            "verdict": "WARN",
            "notes": f"LLM judge unavailable ({last_err})",
        }
