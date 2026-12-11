"""End-to-end tests for the saved model artifact & stateless `predict_pass_options` API."""

from __future__ import annotations

import math

import pytest

from soccer_pass.model import DEFAULT_MODEL_DIR, predict_pass_options
from soccer_pass.schema import BallState, FrameState, PlayerState


def _make_demo_frame(direction: str = "left_to_right") -> FrameState:
    players = [
        PlayerState(id=101, team="home", x=-10.0, y=0.0, vx=2.5, vy=0.2),
        PlayerState(id=102, team="home", x=5.0, y=6.0, vx=3.0, vy=0.0),    # Open, forward
        PlayerState(id=103, team="home", x=8.0, y=-10.0, vx=0.5, vy=0.0),  # Blocked
        PlayerState(id=104, team="home", x=-30.0, y=0.0, vx=0.0, vy=0.0),  # Deep GK
        PlayerState(id=201, team="away", x=-1.0, y=-5.0, vx=0.0, vy=0.0),  # Blocking 101->103
        PlayerState(id=202, team="away", x=7.5, y=-9.0, vx=-1.0, vy=0.0),  # Tightly marking 103
        PlayerState(id=203, team="away", x=25.0, y=0.0, vx=0.0, vy=0.0),
    ]
    ball = BallState(x=-9.7, y=0.0)
    if direction == "right_to_left":
        players = [p.rotated_180() for p in players]
        ball = ball.rotated_180()
    return FrameState(
        frame_id=42,
        timestamp=4.2,
        players=players,
        ball=ball,
        carrier_id=101,
        attacking_direction=direction,  # type: ignore[arg-type]
    )


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "metadata.json").exists(), reason="Model not trained yet")
def test_predict_pass_options_calibrated_and_invariant() -> None:
    f_lr = _make_demo_frame("left_to_right")
    f_rl = _make_demo_frame("right_to_left")

    p_lr = predict_pass_options(f_lr)
    p_rl = predict_pass_options(f_rl)

    assert set(p_lr.keys()) == {102, 103, 104}
    assert math.isclose(sum(p_lr.values()), 1.0, abs_tol=1e-5)
    assert all(0.0 <= v <= 1.0 for v in p_lr.values())

    # Open forward teammate 102 should outrank tightly marked/blocked teammate 103
    assert p_lr[102] > p_lr[103]

    # Exact invariance under 180-degree attacking-direction flip
    for pid in p_lr:
        assert math.isclose(p_lr[pid], p_rl[pid], abs_tol=1e-4)


@pytest.mark.skipif(not (DEFAULT_MODEL_DIR / "metadata.json").exists(), reason="Model not trained yet")
def test_predict_pass_options_handles_missing_or_single_teammate() -> None:
    # No carrier -> empty dict
    f_empty = FrameState(frame_id=1, timestamp=0.1, players=[], ball=None, carrier_id=None)
    assert predict_pass_options(f_empty) == {}

    # Single teammate -> probability 1.0
    f_one = FrameState(
        frame_id=2,
        timestamp=0.2,
        players=[
            PlayerState(id="a", team="T1", x=0.0, y=0.0),
            PlayerState(id="b", team="T1", x=10.0, y=3.0),
        ],
        ball=BallState(x=0.0, y=0.0),
        carrier_id="a",
    )
    assert predict_pass_options(f_one) == {"b": 1.0}
