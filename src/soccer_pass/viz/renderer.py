"""Reusable 2D tactical pitch renderer (Part A & Part B bottom-half interface).

Exposes `render_frame(frame_state, pass_probs, ...)` returning an RGB uint8
NumPy array ready to be saved as an image, encoded into a video, or stacked
directly beneath a broadcast TV frame in Part B.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from soccer_pass.schema import (
    CENTER_CIRCLE_RADIUS,
    FrameState,
    GOAL_AREA_LENGTH,
    GOAL_AREA_WIDTH,
    GOAL_WIDTH,
    HALF_LENGTH,
    HALF_WIDTH,
    PENALTY_ARC_RADIUS,
    PENALTY_AREA_LENGTH,
    PENALTY_AREA_WIDTH,
    PENALTY_SPOT_DIST,
    PITCH_LENGTH,
    PITCH_WIDTH,
    PlayerId,
    PlayerState,
    TeamVisualStyle,
)

# Studio dark tactical theme
BG_COLOR = (11, 18, 32)         # #0B1220
HUD_BG_COLOR = (15, 23, 42)     # #0F172A
HUD_BORDER = (30, 41, 59)       # #1E293B
TURF_DARK = (16, 61, 41)        # #103D29
TURF_LIGHT = (20, 72, 49)       # #144831
LINE_COLOR = (226, 242, 232)
TEXT_PRIMARY = (241, 245, 249)
TEXT_MUTED = (148, 163, 184)
CARRIER_RING = (250, 204, 21)   # Gold #FACC15

# Ranked pass-option palette (RGB): #1 Emerald-Cyan, #2 Amber, #3 Lavender-Sky
OPTION_COLORS: list[tuple[int, int, int]] = [
    (34, 211, 238),   # #1: Vivid Cyan (#22D3EE)
    (251, 191, 36),   # #2: Warm Amber (#FBBF24)
    (167, 139, 250),  # #3: Soft Violet (#A78BFA)
]


@dataclass(slots=True)
class PassFeedbackOverlay:
    """Visual feedback rendered right after a pass is made."""

    passer_xy: tuple[float, float]
    receiver_xy: tuple[float, float]
    receiver_id: PlayerId
    predicted_prob: float
    predicted_rank: int | None  # 1-indexed rank in model predictions, or None
    outcome: str                # "successful" / "unsuccessful" / "offside"
    is_creative: bool           # True when completed & predicted_prob < creative_threshold
    passer_label: str = ""
    receiver_label: str = ""
    ttl_progress: float = 0.0   # 0.0 (just happened) -> 1.0 (fading out)


@dataclass(slots=True)
class RenderConfig:
    """Layout and style configuration for the 2D tactical pitch canvas."""

    width: int = 1280
    height: int = 800
    hud_height: int = 68
    footer_height: int = 44
    pitch_margin_x: int = 58
    pitch_margin_y: int = 26
    top_k_arrows: int = 3
    min_arrow_prob: float = 0.03
    show_velocities: bool = True
    show_camera_fov: bool = True
    dim_extrapolated: bool = True
    show_jersey_numbers: bool = True
    show_hud: bool = True
    show_footer: bool = True
    title: str = "LIVE PASS PROBABILITY RADAR"


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    try:
        h = hex_color.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except Exception:  # noqa: BLE001
        return fallback


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    mpl_ttf_dir = Path(os.path.dirname(matplotlib.__file__)) / "mpl-data" / "fonts" / "ttf"
    candidates = [
        mpl_ttf_dir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("/System/Library/Fonts/HelveticaNeue.ttc"),
    ]
    for path in candidates:
        if path.exists():
            try:
                return ImageFont.truetype(str(path), size=size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


class TacticalPitchRenderer:
    """Fast, reusable 2D tactical renderer caching the static pitch background."""

    def __init__(self, config: RenderConfig | None = None) -> None:
        self.cfg = config or RenderConfig()
        self._compute_geometry()
        self._font_title = _load_font(18, bold=True)
        self._font_sub = _load_font(13, bold=False)
        self._font_badge = _load_font(13, bold=True)
        self._font_num = _load_font(12, bold=True)
        self._font_small = _load_font(11, bold=False)
        self._font_callout_title = _load_font(14, bold=True)
        self._font_callout_sub = _load_font(12, bold=False)
        self._base_pitch_rgb = self._build_static_pitch()

    def _compute_geometry(self) -> None:
        hud_h = self.cfg.hud_height if self.cfg.show_hud else 0
        foot_h = self.cfg.footer_height if self.cfg.show_footer else 0
        avail_w = self.cfg.width - 2 * self.cfg.pitch_margin_x
        avail_h = self.cfg.height - hud_h - foot_h - 2 * self.cfg.pitch_margin_y

        scale_x = avail_w / PITCH_LENGTH
        scale_y = avail_h / PITCH_WIDTH
        self.scale = min(scale_x, scale_y)

        self.pitch_px_w = int(round(PITCH_LENGTH * self.scale))
        self.pitch_px_h = int(round(PITCH_WIDTH * self.scale))
        self.pitch_left = (self.cfg.width - self.pitch_px_w) // 2
        self.pitch_top = hud_h + (self.cfg.height - hud_h - foot_h - self.pitch_px_h) // 2
        self.pitch_right = self.pitch_left + self.pitch_px_w
        self.pitch_bottom = self.pitch_top + self.pitch_px_h

    def world_to_px(self, x: float, y: float) -> tuple[float, float]:
        """Map canonical pitch meters (origin center, +y up) to pixel (px, py)."""
        px = self.pitch_left + (x + HALF_LENGTH) * self.scale
        py = self.pitch_top + (HALF_WIDTH - y) * self.scale
        return px, py

    def _build_static_pitch(self) -> np.ndarray:
        """Pre-render crisp pitch canvas with grass stripes, lines, arcs, and goals."""
        canvas = np.full((self.cfg.height, self.cfg.width, 3), BG_COLOR, dtype=np.uint8)

        # Subtle outer turf border (apron)
        apron = int(round(2.4 * self.scale))
        cv2.rectangle(
            canvas,
            (self.pitch_left - apron, self.pitch_top - apron),
            (self.pitch_right + apron, self.pitch_bottom + apron),
            (12, 46, 32),
            thickness=-1,
        )

        # Alternating mowed turf stripes (18 stripes across 105m)
        n_stripes = 18
        stripe_w = PITCH_LENGTH / n_stripes
        for i in range(n_stripes):
            x0 = -HALF_LENGTH + i * stripe_w
            x1 = x0 + stripe_w
            p0 = self.world_to_px(x0, HALF_WIDTH)
            p1 = self.world_to_px(x1, -HALF_WIDTH)
            col = TURF_LIGHT if i % 2 == 0 else TURF_DARK
            cv2.rectangle(
                canvas,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                col,
                thickness=-1,
            )

        # Overlay crisp anti-aliased pitch lines with slight transparency
        lines = canvas.copy()
        lw = 2

        def line_w(x0: float, y0: float, x1: float, y1: float, thickness: int = lw) -> None:
            p0 = tuple(int(round(v)) for v in self.world_to_px(x0, y0))
            p1 = tuple(int(round(v)) for v in self.world_to_px(x1, y1))
            cv2.line(lines, p0, p1, LINE_COLOR, thickness, cv2.LINE_AA)

        def rect_w(x0: float, y0: float, x1: float, y1: float, thickness: int = lw) -> None:
            p0 = tuple(int(round(v)) for v in self.world_to_px(x0, y0))
            p1 = tuple(int(round(v)) for v in self.world_to_px(x1, y1))
            cv2.rectangle(lines, p0, p1, LINE_COLOR, thickness, cv2.LINE_AA)

        # Outer touchlines & goal lines
        rect_w(-HALF_LENGTH, HALF_WIDTH, HALF_LENGTH, -HALF_WIDTH, lw)
        # Halfway line
        line_w(0.0, HALF_WIDTH, 0.0, -HALF_WIDTH, lw)

        # Center circle & center spot
        cx, cy = (int(round(v)) for v in self.world_to_px(0.0, 0.0))
        r_center = int(round(CENTER_CIRCLE_RADIUS * self.scale))
        cv2.circle(lines, (cx, cy), r_center, LINE_COLOR, lw, cv2.LINE_AA)
        cv2.circle(lines, (cx, cy), 4, LINE_COLOR, -1, cv2.LINE_AA)

        # Left & Right penalty areas, goal areas, penalty spots, penalty arcs, goals
        for side in (-1.0, 1.0):
            gx = side * HALF_LENGTH
            # Penalty area
            rect_w(
                gx,
                PENALTY_AREA_WIDTH / 2.0,
                gx - side * PENALTY_AREA_LENGTH,
                -PENALTY_AREA_WIDTH / 2.0,
                lw,
            )
            # Goal area
            rect_w(
                gx,
                GOAL_AREA_WIDTH / 2.0,
                gx - side * GOAL_AREA_LENGTH,
                -GOAL_AREA_WIDTH / 2.0,
                lw,
            )
            # Penalty spot
            spot_x = gx - side * PENALTY_SPOT_DIST
            sx, sy = (int(round(v)) for v in self.world_to_px(spot_x, 0.0))
            cv2.circle(lines, (sx, sy), 3, LINE_COLOR, -1, cv2.LINE_AA)

            # Penalty arc outside penalty box
            r_arc = int(round(PENALTY_ARC_RADIUS * self.scale))
            dx_box = PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST  # 5.5m
            ang_deg = math.degrees(math.acos(dx_box / PENALTY_ARC_RADIUS))
            if side < 0:
                cv2.ellipse(lines, (sx, sy), (r_arc, r_arc), 0, -ang_deg, ang_deg, LINE_COLOR, lw, cv2.LINE_AA)
            else:
                cv2.ellipse(
                    lines,
                    (sx, sy),
                    (r_arc, r_arc),
                    0,
                    180.0 - ang_deg,
                    180.0 + ang_deg,
                    LINE_COLOR,
                    lw,
                    cv2.LINE_AA,
                )

            # Goal net frame outside goal line
            goal_depth = 2.0
            rect_w(
                gx,
                GOAL_WIDTH / 2.0,
                gx + side * goal_depth,
                -GOAL_WIDTH / 2.0,
                lw,
            )

        # Corner arcs (radius 1.0m)
        r_corner = max(6, int(round(1.0 * self.scale)))
        corners = [
            ((-HALF_LENGTH, HALF_WIDTH), 0, 90),
            ((HALF_LENGTH, HALF_WIDTH), 90, 180),
            ((HALF_LENGTH, -HALF_WIDTH), 180, 270),
            ((-HALF_LENGTH, -HALF_WIDTH), 270, 360),
        ]
        for (wx, wy), a0, a1 in corners:
            px, py = (int(round(v)) for v in self.world_to_px(wx, wy))
            cv2.ellipse(lines, (px, py), (r_corner, r_corner), 0, a0, a1, LINE_COLOR, lw, cv2.LINE_AA)

        cv2.addWeighted(lines, 0.72, canvas, 0.28, 0.0, dst=canvas)

        # Subtle HUD and footer bars
        if self.cfg.show_hud:
            cv2.rectangle(canvas, (0, 0), (self.cfg.width, self.cfg.hud_height), HUD_BG_COLOR, -1)
            cv2.line(
                canvas,
                (0, self.cfg.hud_height - 1),
                (self.cfg.width, self.cfg.hud_height - 1),
                HUD_BORDER,
                1,
            )
        if self.cfg.show_footer:
            y0 = self.cfg.height - self.cfg.footer_height
            cv2.rectangle(canvas, (0, y0), (self.cfg.width, self.cfg.height), HUD_BG_COLOR, -1)
            cv2.line(canvas, (0, y0), (self.cfg.width, y0), HUD_BORDER, 1)

        return canvas

    def render(
        self,
        frame_state: FrameState,
        pass_probs: Mapping[PlayerId, float] | None = None,
        *,
        team_styles: Mapping[str, TeamVisualStyle] | None = None,
        ball_trail: Sequence[tuple[float, float]] | None = None,
        pass_feedback: PassFeedbackOverlay | None = None,
        match_clock: str | None = None,
        subtitle: str | None = None,
        score_text: str | None = None,
        normalize_view: bool = False,
    ) -> np.ndarray:
        """Render a single canonical FrameState + pass probabilities into an RGB uint8 image."""
        fs = frame_state.normalized_left_to_right() if normalize_view else frame_state
        canvas = self._base_pitch_rgb.copy()

        # 1. Optional broadcast camera FOV polygon shading
        if self.cfg.show_camera_fov and fs.camera_polygon and len(fs.camera_polygon) >= 3:
            pts = np.array(
                [self.world_to_px(px, py) for px, py in fs.camera_polygon],
                dtype=np.int32,
            )
            # Clip polygon to pitch bounds visually
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], (255, 255, 255))
            # Mask to pitch interior so FOV highlight doesn't bleed onto HUD
            mask = np.zeros(canvas.shape[:2], dtype=np.uint8)
            cv2.rectangle(
                mask,
                (self.pitch_left, self.pitch_top),
                (self.pitch_right, self.pitch_bottom),
                255,
                -1,
            )
            alpha = 0.055
            blended = (canvas.astype(np.float32) * (1 - alpha) + overlay.astype(np.float32) * alpha).astype(
                np.uint8
            )
            canvas = np.where(mask[:, :, None] > 0, blended, canvas)
            # Subtle FOV border inside pitch
            fov_border = canvas.copy()
            cv2.polylines(fov_border, [pts], True, (186, 230, 253), 1, cv2.LINE_AA)
            canvas = np.where(
                mask[:, :, None] > 0,
                cv2.addWeighted(fov_border, 0.28, canvas, 0.72, 0.0),
                canvas,
            )

        # Build player lookup and default team colors
        player_map: dict[PlayerId, PlayerState] = {p.id: p for p in fs.players}
        styles = self._resolve_team_styles(fs, team_styles)
        carrier = fs.get_carrier()

        # 2. Draw predicted pass arrows (under players so circles & jersey numbers remain crisp)
        player_radius = max(11, int(round(1.38 * self.scale)))
        player_px_centers = [self.world_to_px(p.x, p.y) for p in fs.players]
        arrow_badges: list[tuple[tuple[float, float], str, tuple[int, int, int], float]] = []
        if carrier is not None and pass_probs:
            ranked = sorted(
                [(pid, float(prob)) for pid, prob in pass_probs.items() if pid in player_map],
                key=lambda item: item[1],
                reverse=True,
            )
            top_options = [
                (pid, prob)
                for pid, prob in ranked[: self.cfg.top_k_arrows]
                if prob >= self.cfg.min_arrow_prob
            ]
            # Draw lowest-rank arrows first so rank #1 shaft renders cleanly on top
            arrow_segments: list[tuple[tuple[float, float], tuple[float, float], str, tuple[int, int, int], float]] = []
            for rank_idx in range(len(top_options) - 1, -1, -1):
                pid, prob = top_options[rank_idx]
                target = player_map[pid]
                color = OPTION_COLORS[min(rank_idx, len(OPTION_COLORS) - 1)]
                seg = self._draw_pass_arrow(
                    canvas,
                    carrier,
                    target,
                    prob=prob,
                    rank=rank_idx + 1,
                    color=color,
                )
                if seg is not None:
                    label = f"{prob * 100:.0f}%"
                    arrow_segments.append((seg[0], seg[1], label, color, prob))

            # Place probability pills in rank order (#1 first) with collision avoidance
            # against player circles and higher-priority pills.
            placed_pills: list[tuple[float, float]] = []
            for p0, p1, label, color, prob in reversed(arrow_segments):
                bx, by = self._place_prob_pill(p0, p1, player_px_centers, placed_pills, player_radius)
                placed_pills.append((bx, by))
                arrow_badges.append(((bx, by), label, color, prob))
            # Draw pills lowest-rank first so #1 stays on top if tightly crowded
            arrow_badges.reverse()

        # 3. Draw completed/attempted pass trajectory highlight if feedback active
        if pass_feedback is not None:
            self._draw_pass_feedback_line(canvas, pass_feedback)

        # 4. Draw fading ball trajectory trail
        if ball_trail and len(ball_trail) >= 2:
            n_tr = len(ball_trail)
            for i in range(1, n_tr):
                frac = i / n_tr
                p0 = tuple(int(round(v)) for v in self.world_to_px(*ball_trail[i - 1]))
                p1 = tuple(int(round(v)) for v in self.world_to_px(*ball_trail[i]))
                overlay = canvas.copy()
                cv2.line(overlay, p0, p1, (255, 255, 255), max(1, int(round(3 * frac))), cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.45 * frac, canvas, 1.0 - 0.45 * frac, 0.0, dst=canvas)

        # 5. Draw players (extrapolated first, detected on top, carrier last)
        ordered_players = sorted(
            fs.players,
            key=lambda p: (p.id == fs.carrier_id, p.is_detected),
        )
        for p in ordered_players:
            self._draw_player_circle(
                canvas,
                p,
                style=styles[p.team],
                radius=player_radius,
                is_carrier=(p.id == fs.carrier_id),
                is_feedback_receiver=(
                    pass_feedback is not None and p.id == pass_feedback.receiver_id
                ),
                feedback_creative=(pass_feedback.is_creative if pass_feedback else False),
            )

        # 6. Draw ball on top
        if fs.ball is not None:
            self._draw_ball(canvas, fs.ball.x, fs.ball.y)

        # 7. Render crisp vector typography (numbers, prob badges, HUD, callout, footer) via Pillow
        pil_img = Image.fromarray(canvas)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        # Jersey numbers / track IDs
        if self.cfg.show_jersey_numbers:
            for p in ordered_players:
                px, py = self.world_to_px(p.x, p.y)
                txt = str(p.jersey_number) if p.jersey_number is not None else str(p.id)[-2:]
                style = styles[p.team]
                num_rgb = _hex_to_rgb(style.number_color, (255, 255, 255))
                alpha = 255 if (p.is_detected or not self.cfg.dim_extrapolated) else 150
                draw.text(
                    (px, py),
                    txt,
                    fill=(*num_rgb, alpha),
                    font=self._font_num,
                    anchor="mm",
                )

        # Probability pill badges along arrows
        for (bx, by), label, color, prob in arrow_badges:
            self._draw_prob_pill(draw, bx, by, label, color, prob)

        # HUD & Footer & Pass Feedback Callout
        if self.cfg.show_hud:
            self._draw_hud(
                draw,
                fs=fs,
                styles=styles,
                carrier=carrier,
                pass_probs=pass_probs,
                player_map=player_map,
                match_clock=match_clock,
                subtitle=subtitle,
                score_text=score_text,
            )
        if pass_feedback is not None:
            self._draw_pass_feedback_toast(draw, pass_feedback)
        if self.cfg.show_footer:
            self._draw_footer(draw, fs=fs, styles=styles)

        return np.asarray(pil_img, dtype=np.uint8)

    def _resolve_team_styles(
        self,
        fs: FrameState,
        team_styles: Mapping[str, TeamVisualStyle] | None,
    ) -> dict[str, TeamVisualStyle]:
        defaults = [("#2563EB", "#FFFFFF", "T1"), ("#F43F5E", "#FFFFFF", "T2")]
        resolved: dict[str, TeamVisualStyle] = {}
        seen_teams = sorted({p.team for p in fs.players})
        for idx, tid in enumerate(seen_teams):
            if team_styles and tid in team_styles:
                resolved[tid] = team_styles[tid]
            else:
                col, ncol, acr = defaults[idx % len(defaults)]
                resolved[tid] = TeamVisualStyle(
                    team_id=tid,
                    name=f"Team {tid}",
                    acronym=acr,
                    primary_color=col,
                    number_color=ncol,
                )
        return resolved

    def _draw_pass_arrow(
        self,
        canvas: np.ndarray,
        carrier: PlayerState,
        target: PlayerState,
        *,
        prob: float,
        rank: int,
        color: tuple[int, int, int],
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        sx, sy = self.world_to_px(carrier.x, carrier.y)
        tx, ty = self.world_to_px(target.x, target.y)
        dx, dy = tx - sx, ty - sy
        dist = math.hypot(dx, dy)
        if dist < 24.0:
            return None

        ux, uy = dx / dist, dy / dist
        r_pad = max(14.0, 1.55 * self.scale)
        p0 = (sx + ux * r_pad, sy + uy * r_pad)
        p1 = (tx - ux * (r_pad + 3.0), ty - uy * (r_pad + 3.0))
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 12.0:
            return None

        # Thickness and opacity scale cleanly with probability
        prob_clamped = max(0.03, min(0.85, prob))
        thickness = max(2, int(round(2.0 + 7.5 * (prob_clamped ** 0.75))))
        alpha = min(0.92, 0.28 + 0.72 * (prob_clamped ** 0.55))

        overlay = canvas.copy()
        # Soft outer glow for top-1 / high-probability arrow
        if rank == 1 or prob >= 0.25:
            cv2.line(
                overlay,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                color,
                thickness + 6,
                cv2.LINE_AA,
            )
            cv2.addWeighted(overlay, alpha * 0.22, canvas, 1.0 - alpha * 0.22, 0.0, dst=canvas)
            overlay = canvas.copy()

        # Main shaft + arrowhead
        head_len = max(11.0, min(22.0, 10.0 + 1.8 * thickness))
        head_w = head_len * 0.52
        shaft_end = (p1[0] - ux * (head_len * 0.65), p1[1] - uy * (head_len * 0.65))

        cv2.line(
            overlay,
            (int(round(p0[0])), int(round(p0[1]))),
            (int(round(shaft_end[0])), int(round(shaft_end[1]))),
            color,
            thickness,
            cv2.LINE_AA,
        )
        # Filled triangular arrowhead
        nx, ny = -uy, ux
        base_x = p1[0] - ux * head_len
        base_y = p1[1] - uy * head_len
        tri = np.array(
            [
                [p1[0], p1[1]],
                [base_x + nx * head_w, base_y + ny * head_w],
                [base_x - nx * head_w, base_y - ny * head_w],
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(overlay, tri, color, cv2.LINE_AA)

        # Target halo ring around predicted receiver
        target_r = max(15, int(round(1.75 * self.scale)))
        cv2.circle(
            overlay,
            (int(round(tx)), int(round(ty))),
            target_r,
            color,
            2 if rank == 1 else 1,
            cv2.LINE_AA,
        )
        cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)

        return (p0, p1)

    def _place_prob_pill(
        self,
        p0: tuple[float, float],
        p1: tuple[float, float],
        player_centers: Sequence[tuple[float, float]],
        placed_pills: Sequence[tuple[float, float]],
        player_radius: int,
    ) -> tuple[float, float]:
        """Choose a pill anchor near the arrow midpoint that avoids player circles & other pills."""
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        seg_len = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / seg_len, dx / seg_len

        min_player_clr = float(player_radius) + 21.0
        min_pill_clr_x = 50.0
        min_pill_clr_y = 26.0
        pad_x = 26.0
        pad_y = 14.0

        best_pt = (p0[0] + dx * 0.56, p0[1] + dy * 0.56)
        best_cost = float("inf")

        for t in (0.56, 0.45, 0.66, 0.36, 0.74):
            for perp in (0.0, 18.0, -18.0, 28.0, -28.0):
                cx = p0[0] + dx * t + nx * perp
                cy = p0[1] + dy * t + ny * perp
                # Small preference for staying close to the natural midpoint on the shaft
                cost = abs(t - 0.56) * 28.0 + abs(perp) * 0.55

                # Penalize drifting outside the pitch interior
                if cx < self.pitch_left + pad_x or cx > self.pitch_right - pad_x:
                    cost += 250.0
                if cy < self.pitch_top + pad_y or cy > self.pitch_bottom - pad_y:
                    cost += 250.0

                # Penalize overlapping any player circle
                for px, py in player_centers:
                    d = math.hypot(cx - px, cy - py)
                    if d < min_player_clr:
                        cost += (min_player_clr - d) * 14.0

                # Penalize overlapping already-placed higher-priority pills
                for ox, oy in placed_pills:
                    if abs(cx - ox) < min_pill_clr_x and abs(cy - oy) < min_pill_clr_y:
                        overlap_x = min_pill_clr_x - abs(cx - ox)
                        overlap_y = min_pill_clr_y - abs(cy - oy)
                        cost += (overlap_x + overlap_y) * 12.0

                if cost < best_cost:
                    best_cost = cost
                    best_pt = (cx, cy)
                    if cost == 0.0:
                        return best_pt

        return best_pt

    def _draw_player_circle(
        self,
        canvas: np.ndarray,
        player: PlayerState,
        *,
        style: TeamVisualStyle,
        radius: int,
        is_carrier: bool,
        is_feedback_receiver: bool,
        feedback_creative: bool,
    ) -> None:
        px, py = self.world_to_px(player.x, player.y)
        cx, cy = int(round(px)), int(round(py))
        fill_rgb = _hex_to_rgb(style.primary_color, (37, 99, 235))
        edge_rgb = _hex_to_rgb(style.edge_color, (255, 255, 255))

        alpha = 1.0 if (player.is_detected or not self.cfg.dim_extrapolated) else 0.45

        overlay = canvas.copy()

        # Velocity vector line (0.55s look-ahead visual indicator)
        if self.cfg.show_velocities:
            speed = math.hypot(player.vx, player.vy)
            if speed > 0.6:
                vx_px = player.vx * 0.55 * self.scale
                vy_px = -player.vy * 0.55 * self.scale
                ex = int(round(px + vx_px))
                ey = int(round(py + vy_px))
                cv2.line(overlay, (cx, cy), (ex, ey), (226, 232, 240), 2, cv2.LINE_AA)
                cv2.circle(overlay, (ex, ey), 2, (226, 232, 240), -1, cv2.LINE_AA)

        # Drop shadow
        cv2.circle(overlay, (cx + 1, cy + 2), radius + 1, (5, 10, 18), -1, cv2.LINE_AA)

        # Carrier gold double halo
        if is_carrier:
            cv2.circle(overlay, (cx, cy), radius + 6, CARRIER_RING, 2, cv2.LINE_AA)
            cv2.circle(overlay, (cx, cy), radius + 10, CARRIER_RING, 1, cv2.LINE_AA)

        # Creative/completed receiver pulse ring
        if is_feedback_receiver:
            ring_col = (245, 158, 11) if feedback_creative else (52, 211, 153)
            cv2.circle(overlay, (cx, cy), radius + 7, ring_col, 3, cv2.LINE_AA)

        # Main jersey circle + crisp rim
        cv2.circle(overlay, (cx, cy), radius, fill_rgb, -1, cv2.LINE_AA)
        rim_col = CARRIER_RING if is_carrier else edge_rgb
        cv2.circle(overlay, (cx, cy), radius, rim_col, 2, cv2.LINE_AA)

        if alpha < 0.99:
            cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)
        else:
            canvas[:] = overlay

    def _draw_ball(self, canvas: np.ndarray, bx: float, by: float) -> None:
        px, py = (int(round(v)) for v in self.world_to_px(bx, by))
        overlay = canvas.copy()
        cv2.circle(overlay, (px, py), 10, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0, dst=canvas)
        cv2.circle(canvas, (px, py), 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 6, (15, 23, 42), 2, cv2.LINE_AA)

    def _draw_pass_feedback_line(self, canvas: np.ndarray, fb: PassFeedbackOverlay) -> None:
        fade = max(0.0, 1.0 - fb.ttl_progress)
        if fade <= 0.02:
            return
        p0 = tuple(int(round(v)) for v in self.world_to_px(*fb.passer_xy))
        p1 = tuple(int(round(v)) for v in self.world_to_px(*fb.receiver_xy))

        if fb.outcome != "successful":
            color = (248, 113, 113)  # Coral red
        elif fb.is_creative:
            color = (245, 158, 11)   # Creative amber-gold
        else:
            color = (52, 211, 153)   # Emerald hit

        overlay = canvas.copy()
        cv2.line(overlay, p0, p1, color, 4, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.65 * fade, canvas, 1.0 - 0.65 * fade, 0.0, dst=canvas)

    def _draw_prob_pill(
        self,
        draw: ImageDraw.ImageDraw,
        bx: float,
        by: float,
        label: str,
        color: tuple[int, int, int],
        prob: float,
    ) -> None:
        bbox = draw.textbbox((0, 0), label, font=self._font_badge)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        pad_x, pad_y = 7, 4
        x0 = bx - tw / 2 - pad_x
        y0 = by - th / 2 - pad_y
        x1 = bx + tw / 2 + pad_x
        y1 = by + th / 2 + pad_y
        alpha_bg = int(205 + 40 * min(1.0, prob))
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=9,
            fill=(11, 18, 32, alpha_bg),
            outline=(*color, 235),
            width=2,
        )
        draw.text((bx, by), label, fill=(248, 250, 252, 255), font=self._font_badge, anchor="mm")

    def _draw_hud(
        self,
        draw: ImageDraw.ImageDraw,
        *,
        fs: FrameState,
        styles: Mapping[str, TeamVisualStyle],
        carrier: PlayerState | None,
        pass_probs: Mapping[PlayerId, float] | None,
        player_map: Mapping[PlayerId, PlayerState],
        match_clock: str | None,
        subtitle: str | None,
        score_text: str | None,
    ) -> None:
        # Left block: Title + Match / Subtitle
        draw.text((24, 15), self.cfg.title, fill=(*TEXT_PRIMARY, 255), font=self._font_title)
        sub_parts = []
        if subtitle:
            sub_parts.append(subtitle)
        if score_text:
            sub_parts.append(score_text)
        if match_clock:
            sub_parts.append(match_clock)
        else:
            mins = int(fs.timestamp // 60)
            secs = fs.timestamp % 60
            p_str = f"P{fs.period} · " if fs.period else ""
            sub_parts.append(f"{p_str}{mins:02d}:{secs:04.1f}")
        draw.text((24, 41), "   |   ".join(sub_parts), fill=(*TEXT_MUTED, 255), font=self._font_sub)

        # Right block: Live Top-3 Option Readout
        if carrier is not None and pass_probs:
            ranked = sorted(
                [(pid, float(p)) for pid, p in pass_probs.items() if pid in player_map],
                key=lambda item: item[1],
                reverse=True,
            )[:3]
            rx = self.cfg.width - 24
            # Draw chips right-to-left
            for idx in range(len(ranked) - 1, -1, -1):
                pid, prob = ranked[idx]
                p = player_map[pid]
                col = OPTION_COLORS[min(idx, len(OPTION_COLORS) - 1)]
                num_str = f"#{p.jersey_number}" if p.jersey_number is not None else f"ID {p.id}"
                name_part = f" {p.name}" if p.name else ""
                chip_txt = f"{idx + 1}. {num_str}{name_part}  {prob * 100:.0f}%"
                bb = draw.textbbox((0, 0), chip_txt, font=self._font_sub)
                cw = (bb[2] - bb[0]) + 22
                x0 = rx - cw
                draw.rounded_rectangle(
                    [x0, 18, rx, 50],
                    radius=8,
                    fill=(15, 23, 42, 230),
                    outline=(*col, 220),
                    width=2,
                )
                draw.text(
                    (x0 + cw / 2, 34),
                    chip_txt,
                    fill=(248, 250, 252, 255),
                    font=self._font_sub,
                    anchor="mm",
                )
                rx = x0 - 10

    def _choose_toast_rect(
        self,
        fb: PassFeedbackOverlay,
        box_w: int,
        box_h: int,
    ) -> tuple[int, int, int, int]:
        """Pick a static toast corner with maximum clearance from the pass & receiver.

        Decided solely from fixed pass endpoints (`passer_xy`, `receiver_xy`), so the
        toast stays rock-steady for its entire fade-out without jumping mid-animation.
        Prefers top-right or top-left, falling back to bottom corners only if a long
        far-touchline switch crowds both top corners.
        """
        margin = 12
        top_left = (self.pitch_left + margin, self.pitch_top + margin, self.pitch_left + margin + box_w, self.pitch_top + margin + box_h)
        top_right = (self.pitch_right - margin - box_w, self.pitch_top + margin, self.pitch_right - margin, self.pitch_top + margin + box_h)
        bot_left = (self.pitch_left + margin, self.pitch_bottom - margin - box_h, self.pitch_left + margin + box_w, self.pitch_bottom - margin)
        bot_right = (self.pitch_right - margin - box_w, self.pitch_bottom - margin - box_h, self.pitch_right - margin, self.pitch_bottom - margin)

        rx, ry = self.world_to_px(*fb.receiver_xy)
        px, py = self.world_to_px(*fb.passer_xy)
        mx, my = 0.5 * (rx + px), 0.5 * (ry + py)

        def _point_rect_dist(x: float, y: float, rect: tuple[int, int, int, int]) -> float:
            x0, y0, x1, y1 = rect
            dx = max(x0 - x, 0.0, x - x1)
            dy = max(y0 - y, 0.0, y - y1)
            return math.hypot(dx, dy)

        def _clearance_score(rect: tuple[int, int, int, int], bonus: float = 0.0) -> float:
            d_recv = _point_rect_dist(rx, ry, rect)
            d_pass = _point_rect_dist(px, py, rect)
            d_mid = _point_rect_dist(mx, my, rect)
            # Receiver carries the ball & active outgoing arrows, so weight clearance heavily
            return 2.0 * min(d_recv, 220.0) + 1.0 * min(d_pass, 180.0) + 0.6 * min(d_mid, 180.0) + bonus

        # Check top-left vs top-right first (slight tie-break toward top-right)
        tl_min = min(_point_rect_dist(rx, ry, top_left), _point_rect_dist(px, py, top_left))
        tr_min = min(_point_rect_dist(rx, ry, top_right), _point_rect_dist(px, py, top_right))
        if max(tl_min, tr_min) >= 28.0:
            return top_left if _clearance_score(top_left) > _clearance_score(top_right, bonus=12.0) else top_right

        # Long far-touchline switch crowding both top corners -> pick clearest among all 4
        candidates = [
            (top_right, 12.0),
            (top_left, 6.0),
            (bot_left, 0.0),
            (bot_right, 0.0),
        ]
        return max(candidates, key=lambda item: _clearance_score(item[0], bonus=item[1]))[0]

    def _draw_pass_feedback_toast(
        self,
        draw: ImageDraw.ImageDraw,
        fb: PassFeedbackOverlay,
    ) -> None:
        fade = max(0.0, 1.0 - fb.ttl_progress)
        if fade <= 0.05:
            return
        alpha = int(235 * fade)

        if fb.outcome != "successful":
            border = (248, 113, 113, alpha)
            accent = (254, 202, 202, alpha)
            headline = "PASS INCOMPLETE"
            detail = f"{fb.passer_label} -> {fb.receiver_label}  (pred {fb.predicted_prob * 100:.1f}%)"
        elif fb.is_creative:
            border = (245, 158, 11, alpha)
            accent = (253, 224, 71, alpha)
            headline = f"CREATIVE PASS  ·  {fb.predicted_prob * 100:.1f}% PROB"
            detail = f"{fb.passer_label} -> {fb.receiver_label}  (unexpected completion)"
        else:
            rank_str = f"Top-{fb.predicted_rank}" if fb.predicted_rank and fb.predicted_rank <= 3 else f"Rank #{fb.predicted_rank}"
            border = (52, 211, 153, alpha)
            accent = (110, 231, 183, alpha)
            headline = f"PASS COMPLETED  ·  {rank_str} ({fb.predicted_prob * 100:.0f}%)"
            detail = f"{fb.passer_label} -> {fb.receiver_label}"

        bb_head = draw.textbbox((0, 0), headline, font=self._font_callout_title)
        bb_det = draw.textbbox((0, 0), detail, font=self._font_callout_sub)
        box_w = max(340, int(max(bb_head[2] - bb_head[0], bb_det[2] - bb_det[0])) + 32)
        box_h = 56
        x0, y0, x1, y1 = self._choose_toast_rect(fb, box_w, box_h)

        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=10,
            fill=(11, 18, 32, int(225 * fade)),
            outline=border,
            width=2,
        )
        draw.text((x0 + 14, y0 + 10), headline, fill=accent, font=self._font_callout_title)
        draw.text((x0 + 14, y0 + 31), detail, fill=(226, 232, 240, alpha), font=self._font_callout_sub)

    def _draw_footer(
        self,
        draw: ImageDraw.ImageDraw,
        *,
        fs: FrameState,
        styles: Mapping[str, TeamVisualStyle],
    ) -> None:
        y_mid = self.cfg.height - self.cfg.footer_height // 2
        x = 24

        # Team swatches
        for st in styles.values():
            col = _hex_to_rgb(st.primary_color, (37, 99, 235))
            draw.ellipse([x, y_mid - 7, x + 14, y_mid + 7], fill=(*col, 255), outline=(255, 255, 255, 220))
            label = f"{st.acronym} ({st.name})"
            draw.text((x + 20, y_mid), label, fill=(*TEXT_PRIMARY, 255), font=self._font_small, anchor="lm")
            bb = draw.textbbox((0, 0), label, font=self._font_small)
            x += (bb[2] - bb[0]) + 40

        # Right side legend: Attacking arrow + Top-1/2/3 swatches
        n_det = sum(1 for p in fs.players if p.is_detected)
        n_tot = len(fs.players)
        atk_txt = "ATK ->" if fs.attacking_direction == "left_to_right" else "<- ATK"
        right_txt = f"Visible: {n_det}/{n_tot} players   |   Possession {atk_txt}   |   105m x 68m Canonical Pitch"
        draw.text(
            (self.cfg.width - 24, y_mid),
            right_txt,
            fill=(*TEXT_MUTED, 255),
            font=self._font_small,
            anchor="rm",
        )


_DEFAULT_RENDERER: TacticalPitchRenderer | None = None


def render_frame(
    frame_state: FrameState,
    pass_probs: Mapping[PlayerId, float] | None = None,
    *,
    team_styles: Mapping[str, TeamVisualStyle] | None = None,
    ball_trail: Sequence[tuple[float, float]] | None = None,
    pass_feedback: PassFeedbackOverlay | None = None,
    match_clock: str | None = None,
    subtitle: str | None = None,
    score_text: str | None = None,
    normalize_view: bool = False,
    config: RenderConfig | None = None,
) -> np.ndarray:
    """Stateless convenience entry point for rendering a canonical FrameState.

    Part B can call `render_frame(frame_state, pass_probs)` directly and stack
    the returned RGB uint8 array beneath a broadcast TV video frame.
    """
    global _DEFAULT_RENDERER
    if config is not None:
        renderer = TacticalPitchRenderer(config)
    else:
        if _DEFAULT_RENDERER is None:
            _DEFAULT_RENDERER = TacticalPitchRenderer()
        renderer = _DEFAULT_RENDERER
    return renderer.render(
        frame_state,
        pass_probs,
        team_styles=team_styles,
        ball_trail=ball_trail,
        pass_feedback=pass_feedback,
        match_clock=match_clock,
        subtitle=subtitle,
        score_text=score_text,
        normalize_view=normalize_view,
    )
