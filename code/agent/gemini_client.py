"""Thread-safe Gemini REST API client with retry, usage tracking, and tool-calling support."""

from __future__ import annotations

import base64
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .db import get_repo_root
from .usage_tracker import UsageTracker


def load_dotenv_if_present(repo_root: Optional[Path] = None) -> None:
    """Load key=value pairs from .env at repo root or code/.env without overriding existing env vars."""
    root = repo_root or get_repo_root()
    for env_path in (root / ".env", root / "code" / ".env"):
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


class GeminiClient:
    """Minimal, reliable REST client for the Google Gemini generateContent API."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        usage_tracker: Optional[UsageTracker] = None,
        timeout_sec: int = 120,
        max_retries: int = 5,
    ) -> None:
        load_dotenv_if_present()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        self.usage_tracker = usage_tracker or UsageTracker()
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._session = requests.Session()

    def ensure_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env at the repository root or export it in your shell."
            )
        return self.api_key

    @staticmethod
    def image_part(image_bytes: bytes, mime_type: str = "image/jpeg") -> Dict[str, Any]:
        return {
            "inlineData": {
                "mimeType": mime_type,
                "data": base64.b64encode(image_bytes).decode("ascii"),
            }
        }

    def generate_content(
        self,
        *,
        model: str,
        contents: List[Dict[str, Any]],
        system_instruction: Optional[str] = None,
        response_mime_type: Optional[str] = None,
        temperature: float = 0.1,
        max_output_tokens: int = 8192,
        tools: Optional[List[Dict[str, Any]]] = None,
        purpose: str = "planner",
        case_id: str = "global",
    ) -> Dict[str, Any]:
        key = self.ensure_api_key()
        url = f"{self.BASE_URL}/{model}:generateContent"
        headers = {"x-goog-api-key": key, "Content-Type": "application/json"}

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type
        if tools:
            payload["tools"] = tools

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._session.post(url, headers=headers, json=payload, timeout=self.timeout_sec)
                if resp.status_code == 429:
                    wait = min(45.0, (2.5**attempt) * 3.0 + random.uniform(1.0, 4.0))
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    wait = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:400]}")
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Gemini API error HTTP {resp.status_code}: {resp.text[:800]}")
                data = resp.json()

                usage = data.get("usageMetadata", {})
                in_tokens = int(usage.get("promptTokenCount", 0) or 0)
                cand_tokens = int(usage.get("candidatesTokenCount", 0) or 0)
                thought_tokens = int(usage.get("thoughtsTokenCount", 0) or 0)
                out_tokens = cand_tokens + thought_tokens
                self.usage_tracker.record(
                    provider="google-gemini",
                    model=model,
                    purpose=purpose,
                    case_id=case_id,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                )
                return data
            except (requests.RequestException, json.JSONDecodeError) as exc:
                last_err = exc
                wait = min(30.0, (2.0**attempt) + random.uniform(0.1, 0.8))
                time.sleep(wait)

        raise RuntimeError(f"Gemini API failed after {self.max_retries} attempts: {last_err}")

    @staticmethod
    def extract_text(response_json: Dict[str, Any]) -> str:
        candidates = response_json.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        texts = [p["text"] for p in parts if "text" in p]
        return "\n".join(texts).strip()

    @staticmethod
    def extract_function_calls(response_json: Dict[str, Any]) -> List[Dict[str, Any]]:
        candidates = response_json.get("candidates") or []
        if not candidates:
            return []
        parts = candidates[0].get("content", {}).get("parts", [])
        return [p["functionCall"] for p in parts if "functionCall" in p]
