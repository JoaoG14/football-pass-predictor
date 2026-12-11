"""Reproducible downloader for SkillCorner Open Data (A-League 2024/25)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import requests
from tqdm import tqdm

RAW_BASE_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
LFS_BASE_URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"

DEFAULT_RAW_DIR = Path("data/raw/skillcorner")


def fetch_match_catalog(timeout: int = 30) -> list[dict]:
    """Fetch the official SkillCorner open-data matches catalog."""
    url = f"{RAW_BASE_URL}/matches.json"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _download_file(url: str, dest: Path, min_bytes: int = 512, timeout: int = 120) -> Path:
    """Download `url` to `dest` atomically, skipping if already valid."""
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    size = tmp.stat().st_size
    if size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file {dest.name} is unexpectedly small ({size} bytes) — "
            "possibly an unresolved Git LFS pointer."
        )
    tmp.replace(dest)
    return dest


def download_match(match_id: str | int, raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Download match.json, dynamic_events.csv, and tracking_extrapolated.jsonl for one match."""
    mid = str(match_id)
    match_dir = raw_dir / mid
    match_dir.mkdir(parents=True, exist_ok=True)

    files = [
        (f"{RAW_BASE_URL}/matches/{mid}/{mid}_match.json", match_dir / f"{mid}_match.json", 512),
        (
            f"{RAW_BASE_URL}/matches/{mid}/{mid}_dynamic_events.csv",
            match_dir / f"{mid}_dynamic_events.csv",
            10_000,
        ),
        (
            f"{LFS_BASE_URL}/matches/{mid}/{mid}_tracking_extrapolated.jsonl",
            match_dir / f"{mid}_tracking_extrapolated.jsonl",
            1_000_000,  # Guard against 133-byte LFS pointer files
        ),
    ]
    for url, dest, min_bytes in files:
        _download_file(url, dest, min_bytes=min_bytes)
    return match_dir


def download_skillcorner_matches(
    raw_dir: Path = DEFAULT_RAW_DIR,
    match_ids: Iterable[str | int] | None = None,
    max_matches: int | None = None,
    workers: int = 4,
) -> list[str]:
    """Download closed matches from SkillCorner Open Data.

    Returns the list of downloaded match IDs in deterministic chronological order.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    catalog = fetch_match_catalog()
    (raw_dir / "matches.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")

    closed = [m for m in catalog if m.get("status") == "closed"]
    # Sort chronologically (oldest -> newest) for deterministic match-level splitting
    closed.sort(key=lambda m: (m.get("date_time", ""), int(m["id"])))

    if match_ids is not None:
        wanted = {str(m) for m in match_ids}
        selected = [str(m["id"]) for m in closed if str(m["id"]) in wanted]
    else:
        selected = [str(m["id"]) for m in closed]
        if max_matches is not None:
            selected = selected[:max_matches]

    downloaded: list[str] = []
    failed: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(download_match, mid, raw_dir): mid for mid in selected}
        for fut in tqdm(as_completed(future_map), total=len(future_map), desc="Downloading matches"):
            mid = future_map[fut]
            try:
                fut.result()
                downloaded.append(mid)
            except Exception as exc:  # noqa: BLE001
                failed.append((mid, str(exc)))

    if failed:
        details = "; ".join(f"{mid}: {err}" for mid, err in failed)
        raise RuntimeError(f"Failed to download {len(failed)} match(es): {details}")

    # Preserve chronological order
    order = {mid: i for i, mid in enumerate(selected)}
    downloaded.sort(key=lambda mid: order[mid])
    return downloaded
