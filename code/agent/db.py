"""Read-only SQLite and file dataset accessors."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def get_repo_root() -> Path:
    """Resolve the repository root containing `dataset/`."""
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "dataset").is_dir():
            return parent
    raise FileNotFoundError("Could not locate dataset/ directory from repo root.")


class DatasetRepository:
    """Thread-safe read-only accessor for all challenge SQLite DBs, briefs, and CSVs."""

    DB_FILES = (
        "ads",
        "case_scopes",
        "ad_limits",
        "delivery_report",
        "outcome_reports",
        "secondary_reports",
        "ab_tests",
        "video_segment_metrics",
    )

    def __init__(self, repo_root: Optional[Path] = None, dataset_dir: Optional[Path] = None) -> None:
        self.repo_root = Path(repo_root) if repo_root else get_repo_root()
        if dataset_dir is not None:
            ds_path = Path(dataset_dir)
            self.dataset_dir = ds_path if ds_path.is_absolute() else (self.repo_root / ds_path)
        else:
            self.dataset_dir = self.repo_root / "dataset"
        self._briefs_by_campaign: Optional[Dict[str, Dict[str, str]]] = None

    def _connect(self, db_name: str) -> sqlite3.Connection:
        db_path = self.dataset_dir / f"{db_name}.sqlite"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def query(self, db_name: str, sql: str, params: tuple[Any, ...] = ()) -> List[Dict[str, Any]]:
        conn = self._connect(db_name)
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def load_requests(self, csv_path: Optional[Path] = None) -> pd.DataFrame:
        path = Path(csv_path) if csv_path else (self.dataset_dir / "marketing_requests.csv")
        if not path.is_absolute():
            path = self.repo_root / path
        return pd.read_csv(path)

    def load_briefs(self) -> Dict[str, Dict[str, str]]:
        if self._briefs_by_campaign is not None:
            return self._briefs_by_campaign
        briefs: Dict[str, Dict[str, str]] = {}
        briefs_dir = self.dataset_dir / "campaign_briefs"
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
        self._briefs_by_campaign = briefs
        return briefs

    def get_campaign_brief(self, campaign_id: str) -> Optional[Dict[str, str]]:
        return self.load_briefs().get(campaign_id)

    def resolve_media_paths(self, media_path: Optional[str]) -> List[Path]:
        """Resolve one or more newline-separated media paths against dataset_dir."""
        if not media_path:
            return []
        paths: List[Path] = []
        for raw_line in str(media_path).splitlines():
            rel = raw_line.strip()
            if not rel:
                continue
            p = self.dataset_dir / rel
            if p.is_file():
                paths.append(p)
        return paths

    def resolve_media_path(self, media_path: Optional[str]) -> Optional[Path]:
        paths = self.resolve_media_paths(media_path)
        return paths[0] if paths else None
