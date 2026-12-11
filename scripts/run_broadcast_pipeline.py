"""CLI: End-to-end Part B Broadcast CV -> Canonical FrameState -> Split-Screen Demo.

Accepts any wide-angle broadcast soccer MP4 clip (or downloads a sample clip via
`--sample-clip`), runs detection + ByteTrack + 32-keypoint pitch homography +
clip-locked team clustering + causal kinematics + debounced possession attribution,
saves canonical FrameStates as JSONL, and renders a split-screen H.264 MP4 + GIF
powered by Part A's trained PassPredictor and TacticalPitchRenderer.

Examples:
    # Run end-to-end on a local broadcast clip (15s window)
    uv run python scripts/run_broadcast_pipeline.py \\
        --video data/broadcast/clips/2e57b9_0.mp4 --start-sec 0 --duration-sec 15

    # Re-render split-screen video/GIF instantly from saved JSONL tracks (no CV re-run)
    uv run python scripts/run_broadcast_pipeline.py \\
        --from-tracks data/broadcast/tracks/2e57b9_0.jsonl --debug-overlays
"""

from __future__ import annotations

import argparse
from pathlib import Path

from soccer_pass.cv import (
    SplitScreenConfig,
    ensure_sample_clip,
    ensure_weights,
    extract_broadcast_tracks,
    load_broadcast_tracks,
    render_split_screen_demo,
    save_broadcast_tracks,
)
from soccer_pass.model import DEFAULT_MODEL_DIR


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Soccer Next-Pass Predictor end-to-end on a broadcast TV clip."
    )
    src_group = parser.add_mutually_exclusive_group(required=False)
    src_group.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to any local wide-angle broadcast soccer MP4 clip.",
    )
    src_group.add_argument(
        "--sample-clip",
        type=str,
        default=None,
        help="Download & run one of the bundled open sample clips (e.g., 2e57b9_0.mp4, 0bfacc_0.mp4).",
    )
    src_group.add_argument(
        "--from-tracks",
        type=Path,
        default=None,
        help="Skip CV extraction and render directly from a saved canonical tracks JSONL file.",
    )

    parser.add_argument("--start-sec", type=float, default=0.0, help="Clip start time in seconds.")
    parser.add_argument("--duration-sec", type=float, default=None, help="Clip duration in seconds (default: full clip).")
    parser.add_argument("--device", type=str, default="auto", help="Inference device: auto, mps, cuda, cpu.")
    parser.add_argument(
        "--team0-dir",
        type=str,
        choices=["left_to_right", "right_to_left"],
        default=None,
        help="Optional explicit attacking direction override for team_0 (light kit).",
    )
    parser.add_argument("--team0-name", type=str, default=None, help="Optional display name for team_0.")
    parser.add_argument("--team0-acronym", type=str, default=None, help="Optional 3-letter acronym for team_0.")
    parser.add_argument("--team1-name", type=str, default=None, help="Optional display name for team_1.")
    parser.add_argument("--team1-acronym", type=str, default=None, help="Optional 3-letter acronym for team_1.")

    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Part A PassPredictor artifact directory.")
    parser.add_argument("--tracks-out", type=Path, default=None, help="Path to export canonical FrameState JSONL.")
    parser.add_argument(
        "--out-mp4",
        type=Path,
        default=Path("artifacts/demos/broadcast_split_screen_demo.mp4"),
        help="Output split-screen H.264 MP4 path.",
    )
    parser.add_argument(
        "--out-gif",
        type=Path,
        default=Path("artifacts/demos/broadcast_split_screen_demo.gif"),
        help="Output optimized GIF path (pass --no-gif to skip).",
    )
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF export.")
    parser.add_argument(
        "--keyframes-dir",
        type=Path,
        default=Path("artifacts/demos"),
        help="Directory to save split-screen keyframe PNG snapshots.",
    )
    parser.add_argument("--ema-alpha", type=float, default=0.26, help="EMA smoothing alpha for pass arrows.")
    parser.add_argument("--no-broadcast-arcs", action="store_true", help="Hide projected pass-option arcs on broadcast pitch.")
    parser.add_argument("--debug-overlays", action="store_true", help="Draw pitch wireframe, 32 keypoints & calibration stats.")
    parser.add_argument("--subtitle", type=str, default=None, help="Optional radar HUD subtitle.")
    parser.add_argument("--no-ball-model", action="store_true", help="Skip dedicated ball YOLO model (faster, uses player model ball class).")
    args = parser.parse_args()

    if args.from_tracks is not None:
        print(f"Loading canonical broadcast tracks from {args.from_tracks} ...")
        clip_result = load_broadcast_tracks(args.from_tracks)
    else:
        if args.video is not None:
            video_path = args.video
        else:
            clip_name = args.sample_clip or "2e57b9_0.mp4"
            video_path = ensure_sample_clip(clip_name)

        weights = ensure_weights(include_ball_detector=not args.no_ball_model)
        team_names_display = None
        if args.team0_name or args.team1_name:
            team_names_display = (
                (args.team0_name or "Light Kit", args.team0_acronym or "TMA"),
                (args.team1_name or "Dark Kit", args.team1_acronym or "TMB"),
            )

        clip_result = extract_broadcast_tracks(
            video_path,
            weights=weights,
            start_sec=args.start_sec,
            duration_sec=args.duration_sec,
            device=args.device,
            team0_attack_dir=args.team0_dir,
            team_names_display=team_names_display,
        )

        tracks_out = args.tracks_out or Path("data/broadcast/tracks") / f"{video_path.stem}.jsonl"
        save_broadcast_tracks(clip_result, tracks_out)
        print(f"Saved canonical FrameState tracks ({len(clip_result.frames)} frames) -> {tracks_out}")

    # Print concise CV quality summary
    n_f = len(clip_result.frames)
    n_kp_cal = sum(1 for ov in clip_result.overlays if ov.calibration_source == "keypoints")
    n_flow_cal = sum(1 for ov in clip_result.overlays if ov.calibration_source == "optical_flow")
    n_ball = sum(1 for fs in clip_result.frames if fs.ball is not None)
    n_carrier = sum(1 for fs in clip_result.frames if fs.carrier_id is not None)
    avg_players = sum(len(fs.players) for fs in clip_result.frames) / max(1, n_f)
    kp_errs = [ov.reproj_error_m for ov in clip_result.overlays if ov.calibration_source == "keypoints" and ov.reproj_error_m > 0]
    med_err = sorted(kp_errs)[len(kp_errs) // 2] if kp_errs else 0.0

    print("\n=== Broadcast CV Extraction Summary ===")
    print(f"  Video:           {clip_result.video_path.name} ({clip_result.frame_width}x{clip_result.frame_height} @ {clip_result.fps:.1f}fps)")
    print(f"  Frames:          {n_f} ({n_f / clip_result.fps:.1f}s)")
    print(f"  Calibration:     {n_kp_cal}/{n_f} keypoints (median reproj {med_err:.2f}m), {n_flow_cal} optical-flow fallback")
    print(f"  Avg players/fr:  {avg_players:.1f} on-pitch (referees excluded)")
    print(f"  Ball coverage:   {n_ball}/{n_f} frames ({100.0 * n_ball / max(1, n_f):.1f}%)")
    print(f"  Possession:      {n_carrier}/{n_f} frames ({100.0 * n_carrier / max(1, n_f):.1f}%)")
    print(f"  Attacking dirs:  {clip_result.team_attacking_dirs}")
    print(f"  Detected passes: {len(clip_result.detected_passes)}")
    for ev in clip_result.detected_passes:
        print(
            f"    Pass [{ev.team}] f{ev.pass_frame}->f{ev.reception_frame}: "
            f"ID {ev.passer_id} -> ID {ev.receiver_id} ({ev.distance_m:.1f}m)"
        )

    split_cfg = SplitScreenConfig(
        ema_alpha=args.ema_alpha,
        show_broadcast_arcs=not args.no_broadcast_arcs,
        debug_overlays=args.debug_overlays,
    )
    out_info = render_split_screen_demo(
        clip_result,
        out_mp4=args.out_mp4,
        out_gif=None if args.no_gif else args.out_gif,
        keyframes_dir=args.keyframes_dir,
        model_dir=args.model_dir,
        config=split_cfg,
        subtitle=args.subtitle,
    )
    print(f"\nRendered split-screen MP4 -> {out_info['mp4_path']}")
    if out_info["gif_path"] is not None:
        print(f"Exported split-screen GIF -> {out_info['gif_path']}")
    for kp in out_info["keyframes"]:
        print(f"Saved keyframe PNG        -> {kp}")


if __name__ == "__main__":
    main()
