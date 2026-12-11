"""CLI: Render a polished 15-25s 2D tactical pass-prediction demo from a held-out test match.

Automatically scans held-out test matches (if --auto-select is set) to find a
continuous, high-tempo 20-second sequence featuring multiple passes, accurate
top-3 predictions, and at least one unexpected/creative completed pass (<15% prob).
Outputs:
  - H.264 MP4 video (20fps via 2x kinematic interpolation for smooth playback)
  - Palette-optimized GIF
  - Keyframe PNG snapshots (live prediction + creative pass callout)
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

from PIL import Image

from soccer_pass.data import (
    DEFAULT_RAW_DIR,
    iter_canonical_frames,
    load_match_metadata,
    load_pass_events,
)
from soccer_pass.model import DEFAULT_MODEL_DIR, PassPredictor
from soccer_pass.schema import BallState, FrameState, PassEvent, PlayerState
from soccer_pass.viz import (
    PassFeedbackOverlay,
    PassProbabilitySmoother,
    RenderConfig,
    TacticalPitchRenderer,
    encode_mp4_from_frames,
    mp4_to_gif,
)


def _interpolate_frame(f0: FrameState, f1: FrameState, alpha: float) -> FrameState:
    """Linearly interpolate player & ball coordinates between two adjacent tracking frames."""
    if alpha <= 0.0:
        return f0
    if alpha >= 1.0:
        return f1

    p1_map = {p.id: p for p in f1.players}
    players: list[PlayerState] = []
    for p0 in f0.players:
        p1 = p1_map.get(p0.id)
        if p1 is None:
            players.append(p0)
        else:
            players.append(
                PlayerState(
                    id=p0.id,
                    team=p0.team,
                    x=p0.x + alpha * (p1.x - p0.x),
                    y=p0.y + alpha * (p1.y - p0.y),
                    vx=p0.vx + alpha * (p1.vx - p0.vx),
                    vy=p0.vy + alpha * (p1.vy - p0.vy),
                    is_detected=p0.is_detected or p1.is_detected,
                    jersey_number=p0.jersey_number,
                    name=p0.name,
                )
            )

    ball = f0.ball
    if f0.ball is not None and f1.ball is not None:
        ball = BallState(
            x=f0.ball.x + alpha * (f1.ball.x - f0.ball.x),
            y=f0.ball.y + alpha * (f1.ball.y - f0.ball.y),
            z=(
                f0.ball.z + alpha * (f1.ball.z - f0.ball.z)
                if f0.ball.z is not None and f1.ball.z is not None
                else f0.ball.z
            ),
            vx=f0.ball.vx + alpha * (f1.ball.vx - f0.ball.vx),
            vy=f0.ball.vy + alpha * (f1.ball.vy - f0.ball.vy),
        )

    cam_poly = f0.camera_polygon
    if f0.camera_polygon and f1.camera_polygon and len(f0.camera_polygon) == len(f1.camera_polygon):
        cam_poly = [
            (a[0] + alpha * (b[0] - a[0]), a[1] + alpha * (b[1] - a[1]))
            for a, b in zip(f0.camera_polygon, f1.camera_polygon)
        ]

    return FrameState(
        frame_id=f0.frame_id,
        timestamp=f0.timestamp + alpha * (f1.timestamp - f0.timestamp),
        players=players,
        ball=ball,
        carrier_id=f0.carrier_id,
        attacking_direction=f0.attacking_direction,
        period=f0.period,
        match_id=f0.match_id,
        camera_polygon=cam_poly,
    )


def _auto_select_demo_window(
    test_match_ids: list[str],
    raw_dir: Path,
    predictor: PassPredictor,
    duration_sec: float,
    creative_threshold: float,
) -> tuple[str, int, int]:
    """Find a continuous, high-tempo held-out window with both Top-1 hits and a creative pass."""
    win_frames = int(round(duration_sec * 10.0))
    best_score = -1.0
    best_choice: tuple[str, int, int] | None = None

    for mid in test_match_ids:
        match_dir = raw_dir / mid
        events = load_pass_events(match_dir, pre_pass_lead_frames=3, include_unsuccessful=True)
        # Group events by period and look for dense windows of continuous passes
        by_period: dict[int, list[PassEvent]] = {}
        for ev in events:
            by_period.setdefault(ev.period, []).append(ev)

        candidate_windows: list[tuple[int, int, list[PassEvent]]] = []
        for period, pevs in by_period.items():
            pevs.sort(key=lambda e: e.pass_frame)
            n = len(pevs)
            for i in range(n):
                start_f = max(pevs[i].decision_frame - 12, 10)
                end_f = start_f + win_frames - 1
                in_win = [e for e in pevs[i:] if e.pass_frame <= end_f - 15]
                if len(in_win) < 6:
                    continue
                # Ensure continuous tempo (no long dead-ball gap > 4.5s between passes)
                gaps = [
                    in_win[k + 1].pass_frame - in_win[k].pass_frame
                    for k in range(len(in_win) - 1)
                ]
                if gaps and max(gaps) > 45:
                    continue
                succ = sum(1 for e in in_win if e.outcome == "successful")
                if succ >= 5:
                    candidate_windows.append((start_f, end_f, in_win))

        # Score top 15 densest candidate windows in this match using real model predictions
        candidate_windows.sort(key=lambda w: len(w[2]), reverse=True)
        top_cands = candidate_windows[:15]
        needed = {e.decision_frame for _, _, evs in top_cands for e in evs}
        if not needed:
            continue
        frame_map = {f.frame_id: f for f in iter_canonical_frames(match_dir, needed_frames=needed)}

        for start_f, end_f, evs in top_cands:
            n_hits = 0
            n_top3 = 0
            n_creative = 0
            for ev in evs:
                fr = frame_map.get(ev.decision_frame)
                if fr is None or ev.passer_id not in {p.id for p in fr.players}:
                    continue
                snap = FrameState(
                    frame_id=fr.frame_id,
                    timestamp=fr.timestamp,
                    players=fr.players,
                    ball=fr.ball,
                    carrier_id=ev.passer_id,
                    attacking_direction=ev.attacking_direction,
                    period=fr.period,
                    match_id=fr.match_id,
                )
                probs = predictor.predict(snap, detected_only=False)
                if not probs or ev.receiver_id not in probs:
                    continue
                ranked = list(probs.keys())
                rank = ranked.index(ev.receiver_id) + 1
                p_recv = probs[ev.receiver_id]
                if rank == 1:
                    n_hits += 1
                if rank <= 3:
                    n_top3 += 1
                if ev.outcome == "successful" and p_recv < creative_threshold and p_recv >= 0.02:
                    n_creative += 1

            # Strongly prefer windows with >=1 creative pass, >=3 top-1 hits, and 6-10 passes
            if n_creative >= 1 and n_hits >= 2:
                score = (
                    3.0 * min(n_creative, 2)
                    + 2.0 * n_hits
                    + 1.0 * n_top3
                    + 0.4 * len(evs)
                )
                if score > best_score:
                    best_score = score
                    best_choice = (mid, start_f, end_f)

    if best_choice is None:
        # Graceful fallback: first dense window in last test match
        mid = test_match_ids[-1]
        return mid, 1000, 1000 + win_frames - 1
    return best_choice


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2D tactical pass-prediction demo video.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--match-id", type=str, default=None, help="Explicit held-out match ID (default: auto-select from test split).")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--duration-sec", type=float, default=20.0)
    parser.add_argument("--interp", type=int, default=2, help="Frame interpolation multiplier (2 = 20fps smooth playback).")
    parser.add_argument("--ema-alpha", type=float, default=0.32, help="Temporal smoothing EMA alpha for pass arrows.")
    parser.add_argument("--creative-threshold", type=float, default=0.15, help="Probability threshold for creative pass callout.")
    parser.add_argument("--out-mp4", type=Path, default=Path("artifacts/demos/heldout_pass_predictor_demo.mp4"))
    parser.add_argument("--out-gif", type=Path, default=Path("artifacts/demos/heldout_pass_predictor_demo.gif"))
    parser.add_argument("--detected-only", action="store_true", help="Restrict inference to broadcast-FOV detected players only.")
    args = parser.parse_args()

    predictor = PassPredictor.load(args.model_dir)
    split_meta = json.loads((args.data_dir / "split_metadata.json").read_text(encoding="utf-8"))
    test_matches: list[str] = split_meta["splits"]["test"]

    if args.match_id is None or args.start_frame is None:
        mid, start_f, end_f = _auto_select_demo_window(
            test_matches,
            args.raw_dir,
            predictor,
            duration_sec=args.duration_sec,
            creative_threshold=args.creative_threshold,
        )
        print(f"Auto-selected held-out test clip: match={mid}, frames={start_f}..{end_f} ({args.duration_sec:.1f}s)")
    else:
        mid = args.match_id
        start_f = args.start_frame
        end_f = start_f + int(round(args.duration_sec * 10.0)) - 1

    match_dir = args.raw_dir / mid
    meta, _ = load_match_metadata(match_dir)
    events = load_pass_events(match_dir, pre_pass_lead_frames=3, include_unsuccessful=True)
    win_events = [e for e in events if start_f <= e.pass_frame <= end_f]
    events_by_pass_frame = {e.pass_frame: e for e in win_events}

    # Load native 10fps canonical frames for the clip
    raw_frames = list(iter_canonical_frames(match_dir, frame_range=(start_f, end_f)))
    if len(raw_frames) < 10:
        raise RuntimeError(f"Insufficient frames ({len(raw_frames)}) in {mid} [{start_f}, {end_f}]")

    # Pre-evaluate model predictions at each pass's decision_frame for exact hit/miss & creative tagging
    frame_lookup = {f.frame_id: f for f in raw_frames}
    pass_eval_info: dict[int, tuple[float, int | None, bool, tuple[float, float], tuple[float, float], str, str]] = {}
    for ev in win_events:
        dec_f = frame_lookup.get(ev.decision_frame) or frame_lookup.get(ev.pass_frame)
        if dec_f is None:
            continue
        snap = FrameState(
            frame_id=dec_f.frame_id,
            timestamp=dec_f.timestamp,
            players=dec_f.players,
            ball=dec_f.ball,
            carrier_id=ev.passer_id,
            attacking_direction=ev.attacking_direction,
            period=dec_f.period,
            match_id=dec_f.match_id,
        )
        probs = predictor.predict(snap, detected_only=args.detected_only)
        p_recv = probs.get(ev.receiver_id, 0.0)
        ranked = list(probs.keys())
        rank = (ranked.index(ev.receiver_id) + 1) if ev.receiver_id in ranked else None
        is_creative = ev.outcome == "successful" and p_recv < args.creative_threshold

        pmap = {p.id: p for p in dec_f.players}
        pp = pmap.get(ev.passer_id)
        rp = pmap.get(ev.receiver_id)
        pxy = (pp.x, pp.y) if pp else (0.0, 0.0)
        rxy = (rp.x, rp.y) if rp else (0.0, 0.0)
        p_lbl = f"#{pp.jersey_number} {pp.name}" if pp and pp.jersey_number and pp.name else str(ev.passer_id)
        r_lbl = f"#{rp.jersey_number} {rp.name}" if rp and rp.jersey_number and rp.name else str(ev.receiver_id)
        pass_eval_info[ev.pass_frame] = (p_recv, rank, is_creative, pxy, rxy, p_lbl, r_lbl)
        tag = "CREATIVE!" if is_creative else (f"Top-{rank}" if rank and rank <= 3 else f"Rank #{rank}")
        print(
            f"  Pass @ frame {ev.pass_frame}: {p_lbl} -> {r_lbl} | "
            f"outcome={ev.outcome} | pred={p_recv * 100:.1f}% ({tag})"
        )

    # Render frames with temporal smoothing + pass feedback callouts
    renderer = TacticalPitchRenderer(
        RenderConfig(
            title=f"SOCCER NEXT-PASS PREDICTOR  ·  {meta.home_team.acronym} vs {meta.away_team.acronym}",
        )
    )
    styles = meta.team_styles_map()
    score_txt = (
        f"{meta.home_team.acronym} {meta.score[0]}-{meta.score[1]} {meta.away_team.acronym}"
        if meta.score
        else None
    )
    smoother = PassProbabilitySmoother(alpha=args.ema_alpha)
    ball_trail: deque[tuple[float, float]] = deque(maxlen=10 * args.interp)

    active_feedback: PassFeedbackOverlay | None = None
    feedback_age = 0
    feedback_ttl_steps = int(18 * args.interp)  # Display callout for 1.8 seconds

    saved_predict_png = False
    saved_creative_png = False
    keyframe_predict_path = args.out_mp4.parent / "demo_keyframe_predict.png"
    keyframe_creative_path = args.out_mp4.parent / "demo_keyframe_creative.png"

    def frame_stream():
        nonlocal active_feedback, feedback_age, saved_predict_png, saved_creative_png
        n_raw = len(raw_frames)
        for i in range(n_raw):
            f0 = raw_frames[i]
            f1 = raw_frames[i + 1] if i + 1 < n_raw else f0

            # Compute smoothed pass probabilities once per native frame
            raw_probs = predictor.predict(f0, detected_only=args.detected_only) if f0.carrier_id is not None else {}
            smoothed_probs = smoother.update(f0.carrier_id, raw_probs)

            # Trigger feedback callout when a ground-truth pass is released
            ev = events_by_pass_frame.get(f0.frame_id)
            if ev is not None and ev.pass_frame in pass_eval_info:
                p_recv, rank, is_creative, pxy, rxy, p_lbl, r_lbl = pass_eval_info[ev.pass_frame]
                active_feedback = PassFeedbackOverlay(
                    passer_xy=pxy,
                    receiver_xy=rxy,
                    receiver_id=ev.receiver_id,
                    predicted_prob=p_recv,
                    predicted_rank=rank,
                    outcome=ev.outcome,
                    is_creative=is_creative,
                    passer_label=p_lbl,
                    receiver_label=r_lbl,
                    ttl_progress=0.0,
                )
                feedback_age = 0

            for sub in range(args.interp):
                alpha = sub / float(args.interp)
                fr = _interpolate_frame(f0, f1, alpha)
                if fr.ball is not None:
                    ball_trail.append((fr.ball.x, fr.ball.y))

                fb_to_draw = None
                if active_feedback is not None:
                    if feedback_age < feedback_ttl_steps:
                        active_feedback.ttl_progress = feedback_age / float(feedback_ttl_steps)
                        fb_to_draw = active_feedback
                        feedback_age += 1
                    else:
                        active_feedback = None

                img = renderer.render(
                    fr,
                    pass_probs=smoothed_probs,
                    team_styles=styles,
                    ball_trail=list(ball_trail),
                    pass_feedback=fb_to_draw,
                    subtitle=f"Held-Out Test Match {meta.match_id}",
                    score_text=score_txt,
                )

                # Save crisp keyframe snapshots for inspection & documentation
                if not saved_predict_png and sub == 0 and len(smoothed_probs) >= 3 and max(smoothed_probs.values()) >= 0.28 and i >= 8:
                    keyframe_predict_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img).save(keyframe_predict_path)
                    saved_predict_png = True

                if (
                    not saved_creative_png
                    and fb_to_draw is not None
                    and fb_to_draw.is_creative
                    and fb_to_draw.ttl_progress < 0.25
                ):
                    keyframe_creative_path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(img).save(keyframe_creative_path)
                    saved_creative_png = True

                yield img

    out_fps = meta.fps * args.interp
    mp4_path = encode_mp4_from_frames(frame_stream(), args.out_mp4, fps=out_fps, crf=18)
    print(f"\nRendered held-out demo MP4 ({out_fps:.0f}fps) -> {mp4_path}")

    gif_path = mp4_to_gif(mp4_path, args.out_gif, fps=min(12.0, out_fps), width=900)
    print(f"Exported optimized GIF -> {gif_path}")
    if saved_predict_png:
        print(f"Saved live-prediction keyframe -> {keyframe_predict_path}")
    if saved_creative_png:
        print(f"Saved creative-pass keyframe -> {keyframe_creative_path}")


if __name__ == "__main__":
    main()
