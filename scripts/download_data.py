"""CLI: Download SkillCorner Open Data matches."""

from __future__ import annotations

import argparse
from pathlib import Path

from soccer_pass.data.download import DEFAULT_RAW_DIR, download_skillcorner_matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SkillCorner Open Data matches.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination directory for raw SkillCorner match files.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="Optional cap on number of closed matches to download (default: all closed matches).",
    )
    parser.add_argument(
        "--match-ids",
        nargs="*",
        default=None,
        help="Specific SkillCorner match IDs to download.",
    )
    parser.add_argument("--workers", type=int, default=4, help="Parallel download workers.")
    args = parser.parse_args()

    ids = download_skillcorner_matches(
        raw_dir=args.raw_dir,
        match_ids=args.match_ids,
        max_matches=args.max_matches,
        workers=args.workers,
    )
    print(f"Downloaded {len(ids)} match(es) into {args.raw_dir}: {', '.join(ids)}")


if __name__ == "__main__":
    main()
