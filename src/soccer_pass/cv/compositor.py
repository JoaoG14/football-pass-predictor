"""Broadcast CV overlay renderer & split-screen compositor (Broadcast top + 2D Radar bottom)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

import cv2
import numpy as np
from PIL import Image, ImageDraw

from soccer_pass.cv.pipeline import BroadcastClipResult, FrameCVOverlayData
from soccer_pass.cv.pitch_calibration import PITCH_WIREFRAME_SEGMENTS, world_to_image
from soccer_pass.model import DEFAULT_MODEL_DIR, PassPredictor
from soccer_pass.schema import FrameState, PlayerId, TeamVisualStyle
from soccer_pass.viz import (
    PassFeedbackOverlay,
    PassProbabilitySmoother,
    RenderConfig,
    TacticalPitchRenderer,
    encode_mp4_from_frames,
    mp4_to_gif,
)
from soccer_pass.viz.renderer import CARRIER_RING, OPTION_COLORS, _hex_to_rgb, _load_font


@dataclass(slots=True)
class SplitScreenConfig:
    """Configuration for split-screen broadcast + 2D tactical radar compositing."""

    width: int = 1280
    broadcast_height: int = 720
    radar_height: int = 640
    divider_height: int = 4
    ema_alpha: float = 0.26
    creative_threshold: float = 0.15
    show_broadcast_arcs: bool = True
    debug_overlays: bool = False
    radar_title: str = "LIVE PASS PROBABILITY RADAR  ·  BROADCAST CV -> PART A ENSEMBLE"


def _scale_pt(
    x: float,
    y: float,
    sx: float,
    sy: float,
) -> tuple[float, float]:
    return x * sx, y * sy


def _place_broadcast_arc_pill(
    pts_draw: np.ndarray,
    player_boxes: list[tuple[float, float, float, float]],
    placed_pills: list[tuple[float, float]],
    out_w: int,
    out_h: int,
) -> tuple[float, float] | None:
    """Pick a crisp anchor along a projected turf pass arc avoiding player bodies & other pills."""
    n = len(pts_draw)
    if n < 2:
        return None
    mid_idx = n // 2
    candidate_indices = [
        idx
        for idx in (mid_idx, max(1, int(n * 0.40)), min(n - 2, int(n * 0.62)), max(1, int(n * 0.30)), min(n - 2, int(n * 0.72)))
        if 0 <= idx < n
    ]
    best_pt: tuple[float, float] | None = None
    best_cost = float("inf")

    for idx in candidate_indices:
        p = pts_draw[idx]
        p_prev = pts_draw[max(0, idx - 1)]
        p_next = pts_draw[min(n - 1, idx + 1)]
        dx = float(p_next[0] - p_prev[0])
        dy = float(p_next[1] - p_prev[1])
        norm = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / norm, dx / norm

        for perp in (0.0, -16.0, 16.0, -26.0, 26.0):
            cx = float(p[0]) + nx * perp
            cy = float(p[1]) + ny * perp
            if not (28.0 < cx < out_w - 28.0 and 50.0 < cy < out_h - 22.0):
                continue

            cost = abs(idx - mid_idx) * 2.5 + abs(perp) * 0.45
            # Penalize overlapping any player's foot/body region
            for bx1, by1, bx2, by2 in player_boxes:
                dx_b = max(bx1 - 14.0 - cx, 0.0, cx - (bx2 + 14.0))
                dy_b = max(by1 - 10.0 - cy, 0.0, cy - (by2 + 10.0))
                d_box = math.hypot(dx_b, dy_b)
                if d_box < 16.0:
                    cost += (16.0 - d_box) * 14.0
            # Penalize overlapping already-placed pills
            for ox, oy in placed_pills:
                if abs(cx - ox) < 48.0 and abs(cy - oy) < 24.0:
                    cost += ((48.0 - abs(cx - ox)) + (24.0 - abs(cy - oy))) * 12.0

            if cost < best_cost:
                best_cost = cost
                best_pt = (cx, cy)
                if cost == 0.0:
                    return best_pt

    return best_pt


def render_broadcast_overlay(
    frame_rgb: np.ndarray,
    frame_state: FrameState,
    overlay_data: FrameCVOverlayData,
    pass_probs: Mapping[PlayerId, float] | None,
    team_styles: Mapping[str, TeamVisualStyle],
    *,
    src_width: int,
    src_height: int,
    show_broadcast_arcs: bool = True,
    debug_overlays: bool = False,
    font_badge=None,
    font_small=None,
) -> np.ndarray:
    """Annotate a broadcast RGB frame with sleek TV-grade foot rings, carrier halo & pass arcs."""
    out = frame_rgb.copy()
    out_h, out_w = out.shape[:2]
    sx = out_w / float(src_width)
    sy = out_h / float(src_height)

    H = np.asarray(overlay_data.homography, dtype=np.float64) if overlay_data.homography else None
    player_map = {p.id: p for p in frame_state.players}
    carrier = frame_state.get_carrier()

    # 1. Optional debug calibration wireframe & keypoints
    if debug_overlays and H is not None:
        wire = out.copy()
        for (x0, y0), (x1, y1) in PITCH_WIREFRAME_SEGMENTS:
            ts = np.linspace(0.0, 1.0, 12)
            seg_w = np.stack([x0 + ts * (x1 - x0), y0 + ts * (y1 - y0)], axis=1)
            try:
                seg_px = world_to_image(H, seg_w)
            except np.linalg.LinAlgError:
                continue
            pts = np.round(seg_px * np.array([[sx, sy]])).astype(np.int32)
            # Filter wildly out-of-frame points
            if np.all(np.isfinite(pts)) and np.max(np.abs(pts)) < 8000:
                cv2.polylines(wire, [pts], False, (56, 189, 248), 2, cv2.LINE_AA)
        cv2.addWeighted(wire, 0.45, out, 0.55, 0.0, dst=out)

        for k_idx, kx, ky, _kc in overlay_data.keypoints_px:
            px, py = int(round(kx * sx)), int(round(ky * sy))
            cv2.circle(out, (px, py), 5, (244, 63, 94), -1, cv2.LINE_AA)
            cv2.putText(
                out,
                str(k_idx),
                (px + 6, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    # 2. Optional subtle projected Top-3 pass-option arcs on the turf (drawn UNDER player rings)
    scaled_player_boxes = [
        (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        for x1, y1, x2, y2 in overlay_data.player_bboxes.values()
    ]
    arc_badges: list[tuple[float, float, str, tuple[int, int, int]]] = []
    if show_broadcast_arcs and carrier is not None and pass_probs and H is not None:
        ranked = sorted(
            [(pid, float(prob)) for pid, prob in pass_probs.items() if pid in player_map],
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        ranked = [(pid, prob) for pid, prob in ranked if prob >= 0.06]
        arc_pill_candidates: list[tuple[int, np.ndarray, str, tuple[int, int, int]]] = []
        # Draw lowest-rank first so #1 renders cleanly on top
        for rank_idx in range(len(ranked) - 1, -1, -1):
            pid, prob = ranked[rank_idx]
            target = player_map[pid]
            color = OPTION_COLORS[min(rank_idx, len(OPTION_COLORS) - 1)]

            # Sample world-space path and project back into broadcast perspective
            ts = np.linspace(0.0, 1.0, 20)
            path_w = np.stack(
                [carrier.x + ts * (target.x - carrier.x), carrier.y + ts * (target.y - carrier.y)],
                axis=1,
            )
            try:
                path_px = world_to_image(H, path_w)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(path_px)):
                continue

            pts_scaled = path_px * np.array([[sx, sy]])
            # Trim endpoints slightly so lines start/end cleanly outside foot ellipses
            if len(pts_scaled) >= 4:
                pts_draw = pts_scaled[1:-1]
            else:
                pts_draw = pts_scaled
            if np.max(np.abs(pts_draw)) > 6000:
                continue

            pts_i32 = np.round(pts_draw).astype(np.int32)
            alpha = min(0.78, 0.26 + 0.65 * (prob ** 0.6))
            thickness = max(2, int(round(2.0 + 4.5 * (prob ** 0.7))))

            arc_layer = out.copy()
            cv2.polylines(arc_layer, [pts_i32], False, color, thickness, cv2.LINE_AA)
            # Small arrowhead at receiver end
            if len(pts_draw) >= 2:
                tip = pts_draw[-1]
                prev = pts_draw[-2]
                dx, dy = float(tip[0] - prev[0]), float(tip[1] - prev[1])
                norm = math.hypot(dx, dy)
                if norm > 2.0:
                    ux, uy = dx / norm, dy / norm
                    nx, ny = -uy, ux
                    hl = 10.0 + thickness
                    hw = hl * 0.48
                    tri = np.array(
                        [
                            [tip[0], tip[1]],
                            [tip[0] - ux * hl + nx * hw, tip[1] - uy * hl + ny * hw],
                            [tip[0] - ux * hl - nx * hw, tip[1] - uy * hl - ny * hw],
                        ],
                        dtype=np.int32,
                    )
                    cv2.fillConvexPoly(arc_layer, tri, color, cv2.LINE_AA)
            cv2.addWeighted(arc_layer, alpha, out, 1.0 - alpha, 0.0, dst=out)

            # Queue percentage pill placement for top-2 options
            if rank_idx <= 1 and prob >= 0.14:
                arc_pill_candidates.append((rank_idx, pts_draw, f"{prob * 100:.0f}%", color))

        # Place #1 pill first so #2 nudges cleanly around it and around nearby players
        placed_arc_pills: list[tuple[float, float]] = []
        for _ridx, pts_draw, label, color in sorted(arc_pill_candidates, key=lambda item: item[0]):
            pt = _place_broadcast_arc_pill(pts_draw, scaled_player_boxes, placed_arc_pills, out_w, out_h)
            if pt is not None:
                placed_arc_pills.append(pt)
                arc_badges.append((pt[0], pt[1], label, color))
        arc_badges.reverse()

    # 3. Sleek perspective foot ellipses for tracked players
    ranked_ids = (
        [pid for pid, _ in sorted(pass_probs.items(), key=lambda kv: kv[1], reverse=True)[:3]]
        if pass_probs
        else []
    )
    for p in frame_state.players:
        bbox = overlay_data.player_bboxes.get(str(p.id))
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        cx = 0.5 * (x1 + x2) * sx
        fy = y2 * sy
        bw = (x2 - x1) * sx
        rx = max(12, min(28, int(round(bw * 0.52))))
        ry = max(5, int(round(rx * 0.36)))

        style = team_styles.get(p.team)
        col = _hex_to_rgb(style.primary_color, (56, 189, 248)) if style else (56, 189, 248)
        is_carrier = p.id == frame_state.carrier_id

        # Soft dark base shadow for contrast against green pitch
        cv2.ellipse(
            out,
            (int(round(cx)), int(round(fy + 1))),
            (rx + 1, ry + 1),
            0,
            -40,
            220,
            (11, 18, 32),
            4,
            cv2.LINE_AA,
        )
        cv2.ellipse(
            out,
            (int(round(cx)), int(round(fy))),
            (rx, ry),
            0,
            -40,
            220,
            col,
            2,
            cv2.LINE_AA,
        )

        # Target option ring highlight on broadcast pitch
        if p.id in ranked_ids and not is_carrier:
            r_idx = ranked_ids.index(p.id)
            opt_col = OPTION_COLORS[min(r_idx, len(OPTION_COLORS) - 1)]
            cv2.ellipse(
                out,
                (int(round(cx)), int(round(fy))),
                (rx + 5, ry + 3),
                0,
                0,
                360,
                opt_col,
                2 if r_idx == 0 else 1,
                cv2.LINE_AA,
            )

        # Gold carrier halo + subtle chevron marker above head
        if is_carrier:
            cv2.ellipse(
                out,
                (int(round(cx)), int(round(fy))),
                (rx + 5, ry + 3),
                0,
                0,
                360,
                CARRIER_RING,
                3,
                cv2.LINE_AA,
            )
            cv2.ellipse(
                out,
                (int(round(cx)), int(round(fy))),
                (rx + 10, ry + 5),
                0,
                -35,
                215,
                CARRIER_RING,
                1,
                cv2.LINE_AA,
            )
            head_y = max(14, int(round(y1 * sy - 10)))
            chev = np.array(
                [
                    [int(round(cx)), head_y + 7],
                    [int(round(cx)) - 7, head_y - 3],
                    [int(round(cx)) + 7, head_y - 3],
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(out, chev, CARRIER_RING, cv2.LINE_AA)
            cv2.polylines(out, [chev], True, (11, 18, 32), 1, cv2.LINE_AA)

        if debug_overlays:
            cv2.putText(
                out,
                f"#{p.id}",
                (int(round(cx)) - 10, max(14, int(round(y1 * sy - 5)))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (248, 250, 252),
                1,
                cv2.LINE_AA,
            )

    # Debug referee rings (subtle gray)
    if debug_overlays:
        for x1, y1, x2, y2 in overlay_data.referee_bboxes:
            cx = int(round(0.5 * (x1 + x2) * sx))
            fy = int(round(y2 * sy))
            cv2.ellipse(out, (cx, fy), (14, 5), 0, 0, 360, (148, 163, 184), 1, cv2.LINE_AA)

    # 4. Tracked ball marker
    if overlay_data.ball_px is not None:
        bx, by = _scale_pt(overlay_data.ball_px[0], overlay_data.ball_px[1], sx, sy)
        if 4 <= bx <= out_w - 4 and 4 <= by <= out_h - 4:
            bxi, byi = int(round(bx)), int(round(by))
            cv2.circle(out, (bxi, byi), 10, (11, 18, 32), 3, cv2.LINE_AA)
            cv2.circle(out, (bxi, byi), 10, (52, 211, 153), 2, cv2.LINE_AA)
            tri = np.array(
                [[bxi, byi - 13], [bxi - 5, byi - 21], [bxi + 5, byi - 21]],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(out, tri, (52, 211, 153), cv2.LINE_AA)

    # 5. Crisp vector typography via Pillow (top broadcast badge + arc % pills)
    pil_img = Image.fromarray(out)
    draw = ImageDraw.Draw(pil_img, "RGBA")
    f_badge = font_badge or _load_font(12, bold=True)
    f_small = font_small or _load_font(11, bold=False)

    # Compact broadcast header pill (top-left)
    pill_txt = "BROADCAST CV  ·  YOLO11 + BYTETRACK + 32-KP HOMOGRAPHY"
    bb = draw.textbbox((0, 0), pill_txt, font=f_badge)
    pw = (bb[2] - bb[0]) + 34
    draw.rounded_rectangle(
        [16, 14, 16 + pw, 40],
        radius=7,
        fill=(11, 18, 32, 200),
        outline=(51, 65, 85, 220),
        width=1,
    )
    # Live emerald dot
    draw.ellipse([27, 23, 35, 31], fill=(52, 211, 153, 255))
    draw.text((43, 27), pill_txt, fill=(241, 245, 249, 255), font=f_badge, anchor="lm")

    if debug_overlays:
        dbg_txt = (
            f"H: {overlay_data.calibration_source}  |  "
            f"kps={overlay_data.n_keypoints}  |  err={overlay_data.reproj_error_m:.2f}m"
        )
        dbb = draw.textbbox((0, 0), dbg_txt, font=f_small)
        dw = (dbb[2] - dbb[0]) + 20
        draw.rounded_rectangle(
            [16, 46, 16 + dw, 68],
            radius=6,
            fill=(11, 18, 32, 200),
            outline=(56, 189, 248, 200),
            width=1,
        )
        draw.text((26, 57), dbg_txt, fill=(186, 230, 253, 255), font=f_small, anchor="lm")

    # Compact % pills along projected pass arcs
    for bx, by, label, color in arc_badges:
        lbb = draw.textbbox((0, 0), label, font=f_badge)
        tw = lbb[2] - lbb[0]
        th = lbb[3] - lbb[1]
        draw.rounded_rectangle(
            [bx - tw / 2 - 6, by - th / 2 - 3, bx + tw / 2 + 6, by + th / 2 + 3],
            radius=7,
            fill=(11, 18, 32, 215),
            outline=(*color, 235),
            width=2,
        )
        draw.text((bx, by), label, fill=(248, 250, 252, 255), font=f_badge, anchor="mm")

    return np.asarray(pil_img, dtype=np.uint8)


def render_split_screen_demo(
    clip_result: BroadcastClipResult,
    *,
    out_mp4: Path,
    out_gif: Path | None = None,
    keyframes_dir: Path | None = None,
    model_dir: Path = DEFAULT_MODEL_DIR,
    config: SplitScreenConfig | None = None,
    subtitle: str | None = None,
) -> dict[str, Path | int | list[Path]]:
    """Run Part A PassPredictor + TacticalPitchRenderer on broadcast tracks and export split-screen MP4/GIF."""
    cfg = config or SplitScreenConfig()
    predictor = PassPredictor.load(model_dir)
    smoother = PassProbabilitySmoother(alpha=cfg.ema_alpha)

    radar_renderer = TacticalPitchRenderer(
        RenderConfig(
            width=cfg.width,
            height=cfg.radar_height,
            hud_height=62,
            footer_height=40,
            pitch_margin_x=56,
            pitch_margin_y=18,
            title=cfg.radar_title,
        )
    )
    font_badge = _load_font(12, bold=True)
    font_small = _load_font(11, bold=False)

    # Pre-compute per-frame raw & smoothed probabilities so pass feedback can evaluate
    # the exact pre-pass decision snapshot (~0.25s before pass release).
    n_frames = len(clip_result.frames)
    raw_probs_by_frame: dict[int, dict[PlayerId, float]] = {}
    smoothed_probs_list: list[dict[PlayerId, float]] = []

    for fs in clip_result.frames:
        raw_p = predictor.predict(fs, detected_only=False) if fs.carrier_id is not None else {}
        raw_probs_by_frame[fs.frame_id] = raw_p
        smoothed_probs_list.append(smoother.update(fs.carrier_id, raw_p))

    # Map detected passes -> PassFeedbackOverlay triggered at reception_frame
    lead_frames = max(1, int(round(0.25 * clip_result.fps)))
    frame_by_id = {fs.frame_id: fs for fs in clip_result.frames}
    feedback_by_frame: dict[int, PassFeedbackOverlay] = {}
    for ev in clip_result.detected_passes:
        # Look up prediction snapshot just prior to pass release
        dec_probs: dict[PlayerId, float] = {}
        for offset in range(lead_frames, -3, -1):
            cand_fid = ev.pass_frame - offset
            cand_fs = frame_by_id.get(cand_fid)
            if cand_fs is not None and cand_fs.carrier_id == ev.passer_id:
                dec_probs = raw_probs_by_frame.get(cand_fid, {})
                if dec_probs:
                    break
        if not dec_probs:
            dec_probs = raw_probs_by_frame.get(ev.pass_frame, {})

        p_recv = float(dec_probs.get(ev.receiver_id, 0.0))
        ranked = list(dec_probs.keys())
        rank = (ranked.index(ev.receiver_id) + 1) if ev.receiver_id in ranked else None
        is_creative = bool(dec_probs) and p_recv < cfg.creative_threshold

        feedback_by_frame[ev.reception_frame] = PassFeedbackOverlay(
            passer_xy=ev.passer_xy,
            receiver_xy=ev.receiver_xy,
            receiver_id=ev.receiver_id,
            predicted_prob=p_recv,
            predicted_rank=rank,
            outcome="successful",
            is_creative=is_creative,
            passer_label=f"ID {ev.passer_id}",
            receiver_label=f"ID {ev.receiver_id}",
            ttl_progress=0.0,
        )

    cap = cv2.VideoCapture(str(clip_result.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source video for compositing: {clip_result.video_path}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_result.start_frame)

    ball_trail: deque[tuple[float, float]] = deque(maxlen=max(12, int(round(0.9 * clip_result.fps))))
    divider = np.full((cfg.divider_height, cfg.width, 3), (30, 41, 59), dtype=np.uint8)
    divider[0, :, :] = (11, 18, 32)
    divider[-1, :, :] = (11, 18, 32)

    active_fb: PassFeedbackOverlay | None = None
    fb_age = 0
    fb_ttl = max(15, int(round(1.6 * clip_result.fps)))

    saved_keyframes: list[Path] = []
    kf_targets = {
        int(n_frames * 0.20): "broadcast_keyframe_1.png",
        int(n_frames * 0.50): "broadcast_keyframe_2.png",
        int(n_frames * 0.80): "broadcast_keyframe_3.png",
    }
    saved_pass_kf = False

    def composite_stream() -> Iterator[np.ndarray]:
        nonlocal active_fb, fb_age, saved_pass_kf
        try:
            for idx in range(n_frames):
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                fs = clip_result.frames[idx]
                ov = clip_result.overlays[idx]
                s_probs = smoothed_probs_list[idx]

                if fs.ball is not None:
                    ball_trail.append((fs.ball.x, fs.ball.y))

                new_fb = feedback_by_frame.get(fs.frame_id)
                if new_fb is not None:
                    active_fb = new_fb
                    fb_age = 0

                fb_to_draw: PassFeedbackOverlay | None = None
                if active_fb is not None:
                    if fb_age < fb_ttl:
                        active_fb.ttl_progress = fb_age / float(fb_ttl)
                        fb_to_draw = active_fb
                        fb_age += 1
                    else:
                        active_fb = None

                # Top panel: Broadcast TV with clean CV overlays
                frame_resized = cv2.resize(
                    frame_bgr,
                    (cfg.width, cfg.broadcast_height),
                    interpolation=cv2.INTER_AREA,
                )
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                top_rgb = render_broadcast_overlay(
                    frame_rgb,
                    fs,
                    ov,
                    s_probs,
                    clip_result.team_styles,
                    src_width=clip_result.frame_width,
                    src_height=clip_result.frame_height,
                    show_broadcast_arcs=cfg.show_broadcast_arcs,
                    debug_overlays=cfg.debug_overlays,
                    font_badge=font_badge,
                    font_small=font_small,
                )

                # Bottom panel: Part A's 2D Tactical Pitch Renderer
                clip_sub = subtitle or f"Broadcast Clip {clip_result.video_path.stem}"
                bottom_rgb = radar_renderer.render(
                    fs,
                    pass_probs=s_probs,
                    team_styles=clip_result.team_styles,
                    ball_trail=list(ball_trail),
                    pass_feedback=fb_to_draw,
                    subtitle=clip_sub,
                )

                stacked = np.vstack([top_rgb, divider, bottom_rgb])

                # Save keyframe PNGs for visual QA and README documentation
                if keyframes_dir is not None:
                    keyframes_dir.mkdir(parents=True, exist_ok=True)
                    if idx in kf_targets:
                        kp = keyframes_dir / kf_targets[idx]
                        Image.fromarray(stacked).save(kp)
                        saved_keyframes.append(kp)
                    if (
                        not saved_pass_kf
                        and fb_to_draw is not None
                        and fb_to_draw.ttl_progress < 0.25
                        and len(s_probs) >= 2
                    ):
                        kp = keyframes_dir / "broadcast_keyframe_pass_feedback.png"
                        Image.fromarray(stacked).save(kp)
                        saved_keyframes.append(kp)
                        saved_pass_kf = True

                yield stacked
        finally:
            cap.release()

    mp4_path = encode_mp4_from_frames(composite_stream(), out_mp4, fps=clip_result.fps, crf=19)

    gif_path: Path | None = None
    if out_gif is not None:
        gif_path = mp4_to_gif(
            mp4_path,
            out_gif,
            fps=min(7.0, clip_result.fps),
            width=500,
            max_colors=128,
        )

    return {
        "mp4_path": mp4_path,
        "gif_path": gif_path,
        "keyframes": saved_keyframes,
        "n_frames": n_frames,
        "n_passes": len(clip_result.detected_passes),
    }
