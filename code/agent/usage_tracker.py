"""Thread-safe LLM/VLM token usage and cost tracking."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List


# Published Gemini API standard per-1M-token USD pricing (update if using different tier).
MODEL_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
    "gemini-2.0-flash": {"input": 0.10, "output": 0.40},
}


@dataclass
class UsageEvent:
    provider: str
    model: str
    purpose: str
    case_id: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


class UsageTracker:
    """Thread-safe tracker for model calls, tokens, and estimated USD costs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: List[UsageEvent] = []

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

    def record(
        self,
        provider: str,
        model: str,
        purpose: str,
        case_id: str,
        input_tokens: int,
        output_tokens: int,
    ) -> UsageEvent:
        cost = self.estimate_cost(model, input_tokens, output_tokens)
        ev = UsageEvent(
            provider=provider,
            model=model,
            purpose=purpose,
            case_id=case_id,
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            cost_usd=cost,
        )
        with self._lock:
            self._events.append(ev)
        return ev

    def extend_from_dicts(self, items: List[Dict[str, Any]]) -> None:
        with self._lock:
            for item in items:
                self._events.append(
                    UsageEvent(
                        provider=item["provider"],
                        model=item["model"],
                        purpose=item["purpose"],
                        case_id=item["case_id"],
                        input_tokens=int(item["input_tokens"]),
                        output_tokens=int(item["output_tokens"]),
                        cost_usd=float(item["cost_usd"]),
                    )
                )

    def snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [asdict(e) for e in self._events]

    def summary(self, num_requests: int) -> Dict[str, Any]:
        with self._lock:
            events = list(self._events)
        by_model: Dict[str, Dict[str, Any]] = {}
        by_purpose: Dict[str, Dict[str, Any]] = {}
        total_calls = len(events)
        total_in = sum(e.input_tokens for e in events)
        total_out = sum(e.output_tokens for e in events)
        total_cost = sum(e.cost_usd for e in events)

        for e in events:
            mkey = f"{e.provider}/{e.model}"
            if mkey not in by_model:
                by_model[mkey] = {
                    "provider": e.provider,
                    "model": e.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                }
            m = by_model[mkey]
            m["calls"] += 1
            m["input_tokens"] += e.input_tokens
            m["output_tokens"] += e.output_tokens
            m["total_tokens"] += e.input_tokens + e.output_tokens
            m["cost_usd"] += e.cost_usd

            if e.purpose not in by_purpose:
                by_purpose[e.purpose] = {
                    "purpose": e.purpose,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                }
            p = by_purpose[e.purpose]
            p["calls"] += 1
            p["input_tokens"] += e.input_tokens
            p["output_tokens"] += e.output_tokens
            p["total_tokens"] += e.input_tokens + e.output_tokens
            p["cost_usd"] += e.cost_usd

        denom = max(num_requests, 1)
        total_tokens = total_in + total_out
        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tokens,
            "avg_tokens_per_request": total_tokens / denom,
            "total_cost_usd": total_cost,
            "avg_cost_per_request_usd": total_cost / denom,
            "by_model": list(by_model.values()),
            "by_purpose": list(by_purpose.values()),
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")

    def render_markdown_report(self, num_requests: int, run_label: str = "Full Scored Run") -> str:
        s = self.summary(num_requests)
        lines = [
            f"# Token Usage and Cost Report ({run_label})",
            "",
            f"- **Requests evaluated in run:** {s['num_requests']}",
            f"- **Total model calls:** {s['total_calls']}",
            f"- **Total input tokens:** {s['total_input_tokens']:,}",
            f"- **Total output tokens:** {s['total_output_tokens']:,}",
            f"- **Total tokens:** {s['total_tokens']:,}",
            f"- **Average tokens per request:** {s['avg_tokens_per_request']:,.2f}",
            f"- **Estimated total cost (USD):** ${s['total_cost_usd']:.6f}",
            f"- **Estimated cost per request (USD):** ${s['avg_cost_per_request_usd']:.6f}",
            "",
            "## Per-Model Breakdown",
            "",
            "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Estimated Cost (USD) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for m in s["by_model"]:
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
        for p in s["by_purpose"]:
            lines.append(
                f"| {p['purpose']} | {p['calls']} | {p['input_tokens']:,} | "
                f"{p['output_tokens']:,} | {p['total_tokens']:,} | ${p['cost_usd']:.6f} |"
            )

        lines.extend(
            [
                "",
                "## Pricing Assumptions",
                "",
                "Costs are estimated from published Google Gemini API standard rates per 1M tokens:",
                "- `gemini-2.5-flash`: $0.30 / 1M input tokens, $2.50 / 1M output tokens",
                "- `gemini-2.5-pro`: $1.25 / 1M input tokens, $10.00 / 1M output tokens",
                "- `gemini-2.5-flash-lite` / `gemini-2.0-flash`: $0.10 / 1M input tokens, $0.40 / 1M output tokens",
                "",
            ]
        )
        return "\n".join(lines)
