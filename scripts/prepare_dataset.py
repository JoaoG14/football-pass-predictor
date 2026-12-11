"""CLI: Extract pre-pass decision snapshots & candidate feature tables across all matches.

Produces two leak-free Parquet datasets using an identical chronological match-level split:
  - data/processed/candidates_full.parquet : all tracked players (10 teammates/pass)
  - data/processed/candidates_fov.parquet  : broadcast-camera-detected players only
                                             (variable teammates/pass, simulating Part B)
  - data/processed/split_metadata.json     : match split assignment & dataset statistics
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from soccer_pass.data import (
    DEFAULT_RAW_DIR,
    create_match_split,
    load_decision_snapshots,
    load_match_metadata,
)
from soccer_pass.features import FEATURE_NAMES, extract_candidate_features

DEFAULT_PROCESSED_DIR = Path("data/processed")


def _process_single_match(
    match_dir_str: str,
    split_name: str,
    pre_pass_lead_frames: int,
) -> tuple[str, pd.DataFrame, pd.DataFrame, dict]:
    """Parse one match into full-pitch and broadcast-FOV candidate DataFrames."""
    match_dir = Path(match_dir_str)
    meta, _ = load_match_metadata(match_dir)
    pairs = load_decision_snapshots(
        match_dir,
        pre_pass_lead_frames=pre_pass_lead_frames,
        include_unsuccessful=True,
    )

    def build_df(detected_only: bool) -> pd.DataFrame:
        rows_meta: list[dict] = []
        feat_blocks: list[np.ndarray] = []

        for ev, snap in pairs:
            if detected_only:
                pmap = {p.id: p for p in snap.players}
                passer_p = pmap.get(ev.passer_id)
                recv_p = pmap.get(ev.receiver_id)
                if passer_p is None or recv_p is None:
                    continue
                if not passer_p.is_detected or not recv_p.is_detected:
                    continue

            cand_ids, X = extract_candidate_features(snap, detected_only=detected_only)
            if len(cand_ids) < 2 or ev.receiver_id not in cand_ids:
                continue

            pass_uid = f"{ev.match_id}_{ev.event_id}"
            feat_blocks.append(X)
            for cid in cand_ids:
                rows_meta.append(
                    {
                        "pass_uid": pass_uid,
                        "match_id": ev.match_id,
                        "split": split_name,
                        "event_id": ev.event_id,
                        "period": ev.period,
                        "pass_frame": ev.pass_frame,
                        "decision_frame": ev.decision_frame,
                        "timestamp": ev.timestamp,
                        "team": ev.team,
                        "passer_id": int(ev.passer_id),
                        "candidate_id": int(cid),
                        "target": 1 if cid == ev.receiver_id else 0,
                        "outcome": ev.outcome,
                    }
                )

        if not feat_blocks:
            return pd.DataFrame()

        meta_df = pd.DataFrame(rows_meta)
        feat_mat = np.vstack(feat_blocks)
        feat_df = pd.DataFrame(feat_mat, columns=list(FEATURE_NAMES))
        return pd.concat([meta_df, feat_df], axis=1)

    df_full = build_df(detected_only=False)
    df_fov = build_df(detected_only=True)

    summary = {
        "match_id": meta.match_id,
        "date_time": meta.date_time,
        "home": meta.home_team.acronym,
        "away": meta.away_team.acronym,
        "split": split_name,
        "passes_full": int(df_full["pass_uid"].nunique()) if len(df_full) else 0,
        "passes_fov": int(df_fov["pass_uid"].nunique()) if len(df_fov) else 0,
    }
    return meta.match_id, df_full, df_fov, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical pass-prediction datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument(
        "--lead-frames",
        type=int,
        default=3,
        help="Pre-pass snapshot lead in frames at 10fps (3 = 0.30s before release).",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Discover downloaded matches sorted chronologically by match.json date_time
    match_dirs = sorted(
        [p for p in raw_dir.iterdir() if p.is_dir() and (p / f"{p.name}_match.json").exists()]
    )
    if len(match_dirs) < 3:
        raise RuntimeError(f"Found only {len(match_dirs)} matches in {raw_dir}; need at least 3.")

    dated = []
    for md in match_dirs:
        meta, _ = load_match_metadata(md)
        dated.append((meta.date_time or "", int(meta.match_id), meta.match_id, md))
    dated.sort()
    chronological_ids = [d[2] for d in dated]
    dir_map = {d[2]: d[3] for d in dated}

    split = create_match_split(chronological_ids)
    print(
        f"Chronological match split ({len(chronological_ids)} matches): "
        f"train={len(split.train)}, val={len(split.val)}, test={len(split.test)}"
    )
    print(f"  val  matches: {split.val}")
    print(f"  test matches: {split.test}")

    full_frames: list[pd.DataFrame] = []
    fov_frames: list[pd.DataFrame] = []
    summaries: list[dict] = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(
                _process_single_match,
                str(dir_map[mid]),
                split.split_for(mid),
                args.lead_frames,
            ): mid
            for mid in chronological_ids
        }
        for fut in tqdm(as_completed(futs), total=len(futs), desc="Extracting features"):
            _, df_full, df_fov, summ = fut.result()
            if len(df_full):
                full_frames.append(df_full)
            if len(df_fov):
                fov_frames.append(df_fov)
            summaries.append(summ)

    order = {mid: i for i, mid in enumerate(chronological_ids)}
    summaries.sort(key=lambda s: order[s["match_id"]])

    all_full = pd.concat(full_frames, ignore_index=True)
    all_fov = pd.concat(fov_frames, ignore_index=True)

    # Sort deterministically by match chronological order -> frame -> candidate_id
    all_full["match_order"] = all_full["match_id"].map(order)
    all_full.sort_values(["match_order", "pass_frame", "pass_uid", "candidate_id"], inplace=True)
    all_full.drop(columns=["match_order"], inplace=True)
    all_full.reset_index(drop=True, inplace=True)

    all_fov["match_order"] = all_fov["match_id"].map(order)
    all_fov.sort_values(["match_order", "pass_frame", "pass_uid", "candidate_id"], inplace=True)
    all_fov.drop(columns=["match_order"], inplace=True)
    all_fov.reset_index(drop=True, inplace=True)

    full_path = out_dir / "candidates_full.parquet"
    fov_path = out_dir / "candidates_fov.parquet"
    all_full.to_parquet(full_path, index=False)
    all_fov.to_parquet(fov_path, index=False)

    meta_out = {
        "pre_pass_lead_frames": args.lead_frames,
        "pre_pass_lead_seconds": args.lead_frames / 10.0,
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
        "splits": split.to_dict(),
        "matches": summaries,
        "totals": {
            "full_passes": int(all_full["pass_uid"].nunique()),
            "full_rows": int(len(all_full)),
            "fov_passes": int(all_fov["pass_uid"].nunique()),
            "fov_rows": int(len(all_fov)),
            "by_split_full": {
                sp: int(all_full.loc[all_full["split"] == sp, "pass_uid"].nunique())
                for sp in ("train", "val", "test")
            },
            "by_split_fov": {
                sp: int(all_fov.loc[all_fov["split"] == sp, "pass_uid"].nunique())
                for sp in ("train", "val", "test")
            },
        },
    }
    (out_dir / "split_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    print("\nDataset preparation complete:")
    print(f"  Full-pitch : {meta_out['totals']['full_passes']:,} passes ({meta_out['totals']['full_rows']:,} candidate rows) -> {full_path}")
    print(f"    by split : {meta_out['totals']['by_split_full']}")
    print(f"  Broadc. FOV: {meta_out['totals']['fov_passes']:,} passes ({meta_out['totals']['fov_rows']:,} candidate rows) -> {fov_path}")
    print(f"    by split : {meta_out['totals']['by_split_fov']}")


if __name__ == "__main__":
    main()
