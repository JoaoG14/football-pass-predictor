"""Tests for 2D tactical pitch renderer and temporal probability smoother."""

from __future__ import annotations

import math

import numpy as np

from soccer_pass.schema import BallState, FrameState, PlayerState
from soccer_pass.viz import (
    PassFeedbackOverlay,
    PassProbabilitySmoother,
    RenderConfig,
    TacticalPitchRenderer,
    render_frame,
)


def test_render_frame_output_shape_and_dtype() -> None:
    frame = FrameState(
        frame_id=10,
        timestamp=12.4,
        players=[
            PlayerState(id=1, team="home", x=-5.0, y=2.0, vx=2.0, vy=1.0, jersey_number=6, name="Grozos"),
            PlayerState(id=2, team="home", x=12.0, y=10.0, vx=3.0, vy=0.0, jersey_number=10, name="May"),
            PlayerState(id=3, team="home", x=8.0, y=-12.0, vx=1.0, vy=-1.0, jersey_number=7),
            PlayerState(id=4, team="away", x=5.0, y=4.0, vx=-1.0, vy=0.5, jersey_number=4),
        ],
        ball=BallState(x=-4.6, y=2.1),
        carrier_id=1,
        attacking_direction="left_to_right",
    )
    probs = {2: 0.62, 3: 0.38}
    fb = PassFeedbackOverlay(
        passer_xy=(-5.0, 2.0),
        receiver_xy=(12.0, 10.0),
        receiver_id=2,
        predicted_prob=0.09,
        predicted_rank=4,
        outcome="successful",
        is_creative=True,
        passer_label="#6",
        receiver_label="#10",
    )
    img = render_frame(
        frame,
        probs,
        ball_trail=[(-7.0, 1.0), (-5.8, 1.5), (-4.6, 2.1)],
        pass_feedback=fb,
        config=RenderConfig(width=960, height=600),
    )
    assert isinstance(img, np.ndarray)
    assert img.shape == (600, 960, 3)
    assert img.dtype == np.uint8


def test_probability_smoother_resets_on_carrier_change() -> None:
    sm = PassProbabilitySmoother(alpha=0.4)
    p1 = sm.update(1, {2: 0.8, 3: 0.2})
    assert math.isclose(p1[2], 0.8, abs_tol=1e-6)

    p2 = sm.update(1, {2: 0.2, 3: 0.8})
    # EMA blend: 0.4 * 0.2 + 0.6 * 0.8 = 0.56
    assert math.isclose(p2[2], 0.56, abs_tol=1e-5)
    assert math.isclose(sum(p2.values()), 1.0, abs_tol=1e-6)

    # New carrier -> immediate snap without stale bleed
    p3 = sm.update(2, {1: 0.15, 3: 0.85})
    assert math.isclose(p3[3], 0.85, abs_tol=1e-6)
    assert 2 not in p3


def test_adaptive_toast_placement_and_pill_clearance() -> None:
    """Toast flips away from active play in top-right; prob pills avoid player circles."""
    renderer = TacticalPitchRenderer(RenderConfig(width=1280, height=640))
    pitch_mid_x = 0.5 * (renderer.pitch_left + renderer.pitch_right)

    # Action in top-right quadrant -> toast must move to top-left
    fb_right = PassFeedbackOverlay(
        passer_xy=(22.0, 12.0),
        receiver_xy=(18.0, 26.0),
        receiver_id=14,
        predicted_prob=0.92,
        predicted_rank=1,
        outcome="successful",
        is_creative=False,
    )
    x0_r, y0_r, x1_r, _ = renderer._choose_toast_rect(fb_right, box_w=340, box_h=56)
    assert 0.5 * (x0_r + x1_r) < pitch_mid_x
    assert y0_r == renderer.pitch_top + 12

    # Action in top-left quadrant -> toast stays in top-right
    fb_left = PassFeedbackOverlay(
        passer_xy=(-24.0, 18.0),
        receiver_xy=(-18.0, 24.0),
        receiver_id=8,
        predicted_prob=0.65,
        predicted_rank=1,
        outcome="successful",
        is_creative=False,
    )
    x0_l, y0_l, x1_l, _ = renderer._choose_toast_rect(fb_left, box_w=340, box_h=56)
    assert 0.5 * (x0_l + x1_l) > pitch_mid_x
    assert y0_l == renderer.pitch_top + 12

    # Pill placement nudges away from a player standing dead-center on the arrow midpoint
    p0 = renderer.world_to_px(-10.0, 0.0)
    p1 = renderer.world_to_px(20.0, 0.0)
    mid = (p0[0] + (p1[0] - p0[0]) * 0.56, p0[1] + (p1[1] - p0[1]) * 0.56)
    chosen = renderer._place_prob_pill(p0, p1, player_centers=[mid], placed_pills=[], player_radius=12)
    assert math.hypot(chosen[0] - mid[0], chosen[1] - mid[1]) >= 16.0
