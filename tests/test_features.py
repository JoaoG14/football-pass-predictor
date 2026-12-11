"""Tests for pure FrameState feature extraction and rotational invariance."""

from __future__ import annotations

import numpy as np

from soccer_pass.features import FEATURE_INDEX, NUM_FEATURES, extract_candidate_features
from soccer_pass.schema import BallState, FrameState, PlayerState


def _sample_frame() -> FrameState:
    return FrameState(
        frame_id=50,
        timestamp=5.0,
        players=[
            PlayerState(id=1, team="A", x=0.0, y=0.0, vx=3.0, vy=0.5),
            PlayerState(id=2, team="A", x=15.0, y=0.0, vx=2.0, vy=0.0),   # Blocked by opp 10
            PlayerState(id=3, team="A", x=10.0, y=14.0, vx=4.0, vy=-1.0), # Open lane
            PlayerState(id=10, team="B", x=7.5, y=0.0, vx=-1.0, vy=0.0),  # Sitting right on 1->2 segment
            PlayerState(id=11, team="B", x=22.0, y=18.0, vx=0.0, vy=0.0),
        ],
        ball=BallState(x=0.3, y=0.1),
        carrier_id=1,
        attacking_direction="left_to_right",
    )


def test_feature_extractor_rotational_invariance() -> None:
    f_lr = _sample_frame()
    # Construct identical pitch rotated 180 deg with right_to_left attacking direction
    f_rl = FrameState(
        frame_id=f_lr.frame_id,
        timestamp=f_lr.timestamp,
        players=[p.rotated_180() for p in f_lr.players],
        ball=f_lr.ball.rotated_180() if f_lr.ball else None,
        carrier_id=f_lr.carrier_id,
        attacking_direction="right_to_left",
    )

    ids_lr, X_lr = extract_candidate_features(f_lr)
    ids_rl, X_rl = extract_candidate_features(f_rl)
    assert ids_lr == ids_rl == [2, 3]
    assert X_lr.shape == (2, NUM_FEATURES)
    np.testing.assert_allclose(X_lr, X_rl, atol=1e-5)


def test_passing_lane_openness_geometry() -> None:
    ids, X = extract_candidate_features(_sample_frame())
    assert ids == [2, 3]
    lane_col = FEATURE_INDEX["min_def_dist_to_lane"]
    ang_col = FEATURE_INDEX["min_def_angle_to_lane"]
    # Candidate 2 has defender 10 directly on the segment
    assert X[0, lane_col] < 1e-4
    assert X[0, ang_col] < 1e-4
    # Candidate 3 has a wide open lane
    assert X[1, lane_col] > 5.0


def test_variable_visibility_edge_cases() -> None:
    # 1 teammate, 0 opponents (extreme partial broadcast camera crop)
    frame = FrameState(
        frame_id=1,
        timestamp=0.1,
        players=[
            PlayerState(id="c", team="home", x=5.0, y=-2.0, vx=1.0, vy=0.0),
            PlayerState(id="t1", team="home", x=18.0, y=4.0, vx=2.0, vy=1.0),
        ],
        ball=None,
        carrier_id="c",
    )
    ids, X = extract_candidate_features(frame)
    assert ids == ["t1"]
    assert X.shape == (1, NUM_FEATURES)
    assert np.all(np.isfinite(X))
