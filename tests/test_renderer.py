"""Tests for 2D tactical pitch renderer and temporal probability smoother."""

from __future__ import annotations

import math

import numpy as np

from soccer_pass.schema import BallState, FrameState, PlayerState
from soccer_pass.viz import PassFeedbackOverlay, PassProbabilitySmoother, RenderConfig, render_frame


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
