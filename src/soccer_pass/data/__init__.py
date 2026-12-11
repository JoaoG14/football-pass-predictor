"""Data download, SkillCorner ingestion, and match-level splitting."""

from soccer_pass.data.download import DEFAULT_RAW_DIR, download_match, download_skillcorner_matches
from soccer_pass.data.skillcorner import (
    iter_canonical_frames,
    load_decision_snapshots,
    load_match_metadata,
    load_pass_events,
)
from soccer_pass.data.splits import MatchSplit, create_match_split

__all__ = [
    "DEFAULT_RAW_DIR",
    "MatchSplit",
    "create_match_split",
    "download_match",
    "download_skillcorner_matches",
    "iter_canonical_frames",
    "load_decision_snapshots",
    "load_match_metadata",
    "load_pass_events",
]
