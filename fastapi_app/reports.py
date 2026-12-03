"""PV park reports: one self-contained HTML page per registry park (`SEL<number>.html`) in the reports folder.

A generated solar result gets the park's report when its location lies within REPORT_RADIUS_M of the park's register
coordinate (read from the "Koordinate (Register)" row at the top of each page). The folder is settings.REPORTS_DIR
(SYNTH_RE_REPORTS_DIR; mounted at /reports in Docker, see compose.yaml).
"""
from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import settings

REPORT_RADIUS_M = float(os.environ.get("SYNTH_RE_REPORT_RADIUS_M", "200"))
_ID_RE = re.compile(r"^SEL\d{6,}$")
_COORD_RE = re.compile(r"Koordinate \(Register\)</th><td>\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*</td>")
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
_lock = threading.Lock()
_cache: Dict[str, Any] = {"key": None, "items": []}


def folder() -> Path:
    return Path(settings.REPORTS_DIR)


def _read_head(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "rb") as f:
            head = f.read(60_000).decode("utf-8", errors="ignore")
    except OSError:
        return None
    m = _COORD_RE.search(head)
    if not m:
        return None
    t = _TITLE_RE.search(head)
    return {"id": path.stem, "title": (t.group(1).strip() if t else path.stem), "lat": float(m.group(1)), "lon": float(m.group(2))}


def index() -> List[Dict[str, Any]]:
    """All reports with their register coordinates; the folder is read again when its contents change."""
    d = folder()
    if not d.is_dir():
        return []
    files = sorted(p for p in d.glob("SEL*.html") if _ID_RE.match(p.stem))
    key = (str(d), tuple((p.name, p.stat().st_mtime_ns) for p in files))
    with _lock:
        if _cache["key"] != key:
            _cache["items"] = [x for x in (_read_head(p) for p in files) if x]
            _cache["key"] = key
        return _cache["items"]


def _distance_m(lat: float, lon: float, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    la1, lo1, la2, lo2 = map(np.radians, (lat, lon, lats, lons))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371008.8 * 2 * np.arcsin(np.sqrt(a))


def find(lat: float, lon: float) -> Optional[Dict[str, Any]]:
    """The report of the park whose register coordinate is nearest to (lat, lon), if within the radius."""
    items = index()
    if not items:
        return None
    d = _distance_m(lat, lon, np.array([i["lat"] for i in items]), np.array([i["lon"] for i in items]))
    k = int(np.argmin(d))
    if d[k] > REPORT_RADIUS_M:
        return None
    return {"id": items[k]["id"], "title": items[k]["title"]}          # no distance: it would reveal the register coordinate


def for_result(meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The report belonging to a generated result: solar results placed at a report park."""
    if meta.get("kind") != "solar":
        return None
    p = meta.get("params") or {}
    if p.get("lat") is None or p.get("lon") is None:
        return None
    try:
        return find(float(p["lat"]), float(p["lon"]))
    except (TypeError, ValueError):
        return None


def file_path(report_id: str) -> Path:
    if not _ID_RE.match(report_id or ""):
        raise FileNotFoundError(report_id)
    p = folder() / f"{report_id}.html"
    if not p.is_file():
        raise FileNotFoundError(report_id)
    return p
