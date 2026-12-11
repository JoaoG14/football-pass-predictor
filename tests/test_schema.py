"""Tests for canonical 105m x 68m schema and coordinate transforms."""

from __future__ import annotations

import math

from soccer_pass.schema import (
    BallState,
    FrameState,
    PITCH_LENGTH,
    PITCH_WIDTH,
    PitchDimensions,
    PlayerState,
)


def test_pitch_rescaling_maps_to_canonical_105_68() -> None:
    dims = PitchDimensions(length=104.0, width=66.0)
    x, y = dims.scale_xy(52.0, -33.0)
    assert math.isclose(x, PITCH_LENGTH / 2.0, abs_tol=1e-6)
    assert math.isclose(y, -PITCH_WIDTH / 2.0, abs_tol=1e-6)


def test_180_rotation_normalization_and_roundtrip() -> None:
    frame = FrameState(
        frame_id=100,
        timestamp=10.0,
        players=[
            PlayerState(id=1, team="home", x=10.0, y=-5.0, vx=2.0, vy=1.0, jersey_number=8),
            PlayerState(id=2, team="home", x=-8.0, y=12.0, vx=-1.5, vy=0.5, jersey_number=10),
            PlayerState(id=3, team="away", x=0.0, y=3.0, vx=0.2, vy=-2.0, jersey_number=4),
        ],
        ball=BallState(x=9.8, y=-4.9, z=0.2, vx=2.1, vy=1.1),
        carrier_id=1,
        attacking_direction="right_to_left",
        camera_polygon=[(-20.0, 30.0), (20.0, 30.0), (15.0, -30.0), (-15.0, -30.0)],
    )

    norm = frame.normalized_left_to_right()
    assert norm.attacking_direction == "left_to_right"
    assert norm.players[0].x == -10.0
    assert norm.players[0].y == 5.0
    assert norm.players[0].vx == -2.0
    assert norm.players[0].vy == -1.0
    assert norm.ball is not None and norm.ball.x == -9.8 and norm.ball.y == 4.9

    # Pairwise distance preserved under 180-degree rotation
    d_orig = math.hypot(frame.players[0].x - frame.players[1].x, frame.players[0].y - frame.players[1].y)
    d_norm = math.hypot(norm.players[0].x - norm.players[1].x, norm.players[0].y - norm.players[1].y)
    assert math.isclose(d_orig, d_norm, abs_tol=1e-9)

    # Serialization round-trip
    restored = FrameState.from_dict(frame.to_dict())
    assert restored.frame_id == frame.frame_id
    assert restored.carrier_id == frame.carrier_id
    assert len(restored.players) == 3
    assert restored.camera_polygon == frame.camera_polygon
