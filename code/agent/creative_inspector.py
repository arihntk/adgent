"""Multimodal VLM creative inspector with ffmpeg keyframe extraction and media-level caching."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from .db import DatasetRepository
from .gemini_client import GeminiClient


CREATIVE_SYSTEM_PROMPT = """You are a senior marketing creative analyst inspecting visual ad assets (single images, multi-card carousels, or timestamped video frames).
Return ONLY valid JSON with these exact keys:
{
  "media_type": "image" | "carousel" | "video",
  "summary": "Concise 2-3 sentence factual summary of what is shown visually across the image/cards/video.",
  "opening_scene": "What appears in the opening frame/second (or main visual / Card 1 for images/carousels), including exact visible text/captions.",
  "visible_text_overlays": [
    {"text": "Exact legible text", "position": "top | upper-middle | center | lower-middle | bottom | card N | timestamp", "language": "English | Marathi | Hindi | Spanish | Telugu | etc."}
  ],
  "product_and_setting": "Exact product model/variant/colorway/flavor/count of items or cups shown (and per-card breakdown for carousels), storefront/location details, and background setting.",
  "key_visual_cues": ["Specific visual cues, UI screens, QR codes, badges, card sequence, or differences that could affect placement eligibility or A/B hypotheses."],
  "timeline_scenes": [
    {"timestamp_range": "00:00-00:01 or Card 1", "description": "What is shown and any visible text"}
  ],
  "potential_compliance_or_mismatch_notes": ["Any city/store address shown, model/SKU/colorway, whether bottom text lies in the bottom 25% (outside a top-75%/76% crop), carousel card count/order notes, or sound-off clarity notes."]
}
Be strictly factual. Do not guess illegible text; quote exact legible text verbatim and note its vertical position (top/middle/bottom and whether near bottom edge) for images, card number for carousels, or timestamp for videos.
For single images, keep timeline_scenes as []. For carousels, list each Card 1..N in timeline_scenes."""


def _probe_video_duration_sec(video_path: Path) -> Optional[float]:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(res.stdout.strip())
    except Exception:
        return None


def _extract_video_frames(
    video_path: Path,
    *,
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
    max_frames: int = 8,
) -> List[Dict[str, Any]]:
    """Sample representative frames from a video (or sub-window) using ffmpeg."""
    duration = _probe_video_duration_sec(video_path) or 6.0
    win_start = max(0.0, start_sec)
    win_end = min(duration, end_sec) if end_sec is not None else duration
    span = max(0.5, win_end - win_start)

    if span <= max_frames:
        count = max(2 if span >= 1.5 else 1, min(max_frames, int(round(span))))
        step = span / count
        timestamps = [round(win_start + (i + 0.25) * step, 2) for i in range(count)]
    else:
        step = span / max_frames
        timestamps = [round(win_start + (i + 0.2) * step, 2) for i in range(max_frames)]
    if start_sec == 0.0 and timestamps and timestamps[0] > 0.3:
        timestamps[0] = 0.15
    timestamps = [min(max(0.0, t), max(0.0, duration - 0.05)) for t in timestamps]

    frames: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for idx, ts in enumerate(timestamps):
            out_jpg = Path(tmpdir) / f"frame_{idx:02d}.jpg"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                str(ts),
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(768,iw)':-2",
                "-q:v",
                "3",
                str(out_jpg),
            ]
            subprocess.run(cmd, capture_output=True, check=False)
            if out_jpg.is_file() and out_jpg.stat().st_size > 0:
                mm = int(ts // 60)
                ss = ts % 60
                frames.append(
                    {
                        "timestamp_sec": ts,
                        "timestamp_label": f"{mm:02d}:{ss:05.2f}",
                        "bytes": out_jpg.read_bytes(),
                    }
                )
    return frames


def _encode_image_bytes(image_path: Path, max_dim: int = 1024, top_pct: float = 100.0) -> bytes:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        if 0 < top_pct < 100.0:
            w, h = im.size
            crop_h = max(1, int(round(h * (top_pct / 100.0))))
            im = im.crop((0, 0, w, crop_h))
        im.thumbnail((max_dim, max_dim))
        with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
            im.save(tmp.name, format="JPEG", quality=85)
            return Path(tmp.name).read_bytes()


class CreativeInspector:
    """Inspects ad creatives via Gemini Vision and caches visual analyses by media_path."""

    def __init__(
        self,
        repo: DatasetRepository,
        client: Optional[GeminiClient] = None,
        cache_path: Optional[Path] = None,
        model: Optional[str] = None,
    ) -> None:
        self.repo = repo
        self.client = client
        self.model = model or os.environ.get("GEMINI_CREATIVE_MODEL", "gemini-2.5-flash")
        self.cache_path = cache_path or (repo.repo_root / "code" / "cache" / "creative_inspections.json")
        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = self._load_cache()

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_path.is_file():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.cache_path)

    def inspect_ad(
        self,
        ad_row: Dict[str, Any],
        *,
        refresh: bool = False,
        case_id: str = "creative_cache",
    ) -> Dict[str, Any]:
        ad_id = ad_row["ad_id"]
        media_rel = ad_row.get("media_path")
        media_files = self.repo.resolve_media_paths(media_rel)
        if not media_files:
            return {
                "ad_id": ad_id,
                "media_path": media_rel,
                "media_type": "text_only",
                "summary": "Text-only ad creative (no image or video asset attached).",
                "opening_scene": ad_row.get("ad_copy") or "",
                "visible_text_overlays": [],
                "product_and_setting": "N/A (text-only)",
                "key_visual_cues": [],
                "timeline_scenes": [],
                "potential_compliance_or_mismatch_notes": [],
            }

        assert media_rel is not None
        with self._lock:
            cached = self._cache.get(media_rel)
            if not refresh and cached:
                return {"ad_id": ad_id, **cached}

        if self.client is None:
            raise RuntimeError(f"GeminiClient is required to inspect uncached media {media_rel}")

        parts: List[Dict[str, Any]] = [
            {
                "text": (
                    f"Brand: {ad_row.get('brand')}\n"
                    f"Media Path: {media_rel}\n"
                    "Inspect the visual asset carefully and return the structured JSON."
                )
            }
        ]

        duration_sec: Optional[float] = None
        if len(media_files) > 1:
            parts.append(
                {
                    "text": (
                        f"Multi-card carousel with {len(media_files)} image cards. "
                        "Inspect EVERY card in order, noting exact visible text, product/colorway/flavor/cup count, and hand/cutout/background details per card:"
                    )
                }
            )
            for idx, mf in enumerate(media_files, start=1):
                img_bytes = _encode_image_bytes(mf, max_dim=768)
                parts.append({"text": f"Card {idx} ({mf.name}):"})
                parts.append(self.client.image_part(img_bytes, "image/jpeg"))
        else:
            media_file = media_files[0]
            ext = media_file.suffix.lower()
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                img_bytes = _encode_image_bytes(media_file)
                parts.append(
                    {
                        "text": (
                            "Full ad image (note exact visible text, addresses, store names, "
                            "product models/colors/counts, and their vertical position top/middle/bottom):"
                        )
                    }
                )
                parts.append(self.client.image_part(img_bytes, "image/jpeg"))
            elif ext in (".mp4", ".mov", ".webm"):
                duration_sec = _probe_video_duration_sec(media_file)
                n_frames = 12 if (duration_sec and duration_sec > 10.0) else 8
                frames = _extract_video_frames(media_file, max_frames=n_frames)
                parts.append(
                    {
                        "text": (
                            f"Video duration: {duration_sec:.2f}s. Sampled frames with timestamps:"
                            if duration_sec
                            else "Sampled video frames:"
                        )
                    }
                )
                for fr in frames:
                    parts.append({"text": f"Frame at {fr['timestamp_label']}:"})
                    parts.append(self.client.image_part(fr["bytes"], "image/jpeg"))
            else:
                raise ValueError(f"Unsupported media extension for {media_file}")

        resp = self.client.generate_content(
            model=self.model,
            contents=[{"role": "user", "parts": parts}],
            system_instruction=CREATIVE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.0,
            max_output_tokens=2048,
            purpose="creative_inspection",
            case_id=case_id,
        )
        raw_text = self.client.extract_text(resp).strip()
        if raw_text.startswith("```"):
            import re as _re
            raw_text = _re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = _re.sub(r"\s*```$", "", raw_text)
        parse_ok = True
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parse_ok = False
            parsed = {"summary": raw_text, "parse_error": True}

        media_record = {
            "media_path": media_rel,
            "duration_sec": round(duration_sec, 2) if duration_sec else None,
            **parsed,
        }
        if parse_ok:
            with self._lock:
                self._cache[media_rel] = media_record
                self._save_cache()
        return {"ad_id": ad_id, **media_record}

    def inspect_focused_media(
        self,
        ad_row: Dict[str, Any],
        *,
        question: str,
        top_pct: float = 100.0,
        start_sec: float = 0.0,
        end_sec: Optional[float] = None,
        card_index: Optional[int] = None,
        case_id: str = "focused_inspect",
    ) -> Dict[str, Any]:
        """On-demand tool for inspecting a cropped image (e.g. top 76%), carousel card(s), or specific video window."""
        media_rel = ad_row.get("media_path")
        media_files = self.repo.resolve_media_paths(media_rel)
        if not media_files:
            return {"ad_id": ad_row["ad_id"], "note": "Text-only ad; no visual asset."}
        if self.client is None:
            raise RuntimeError("GeminiClient is required for focused media inspection.")

        parts: List[Dict[str, Any]] = [
            {
                "text": (
                    f"Ad ID: {ad_row['ad_id']}\nBrand: {ad_row.get('brand')}\n"
                    f"Ad Copy: {ad_row.get('ad_copy')}\nCTA: {ad_row.get('cta')}\n"
                    f"Specific question to verify from this asset: {question}"
                )
            }
        ]
        if len(media_files) > 1:
            selected = (
                [(card_index, media_files[card_index - 1])]
                if (card_index is not None and 1 <= card_index <= len(media_files))
                else list(enumerate(media_files, start=1))
            )
            for idx, mf in selected:
                img_bytes = _encode_image_bytes(mf, max_dim=768, top_pct=top_pct)
                parts.append({"text": f"Carousel Card {idx}/{len(media_files)} ({mf.name}, top {top_pct}%):"})
                parts.append(self.client.image_part(img_bytes, "image/jpeg"))
        else:
            media_file = media_files[0]
            ext = media_file.suffix.lower()
            if ext in (".jpg", ".jpeg", ".png", ".webp"):
                img_bytes = _encode_image_bytes(media_file, top_pct=top_pct)
                parts.append({"text": f"Image (top {top_pct}% of original height):"})
                parts.append(self.client.image_part(img_bytes, "image/jpeg"))
            elif ext in (".mp4", ".mov", ".webm"):
                frames = _extract_video_frames(media_file, start_sec=start_sec, end_sec=end_sec, max_frames=10)
                parts.append({"text": f"Video frames from {start_sec:.2f}s to {end_sec or 'end'}:"})
                for fr in frames:
                    parts.append({"text": f"Frame at {fr['timestamp_label']}:"})
                    parts.append(self.client.image_part(fr["bytes"], "image/jpeg"))

        resp = self.client.generate_content(
            model=self.model,
            contents=[{"role": "user", "parts": parts}],
            system_instruction="Answer factually and concisely based only on the provided pixels/frames. Quote any legible text verbatim.",
            temperature=0.0,
            max_output_tokens=1024,
            purpose="focused_creative_inspection",
            case_id=case_id,
        )
        return {
            "ad_id": ad_row["ad_id"],
            "media_path": media_rel,
            "top_pct": top_pct,
            "window": [start_sec, end_sec],
            "answer": self.client.extract_text(resp),
        }
