"""Unit and integration tests for Part B (Broadcast CV pipeline & Part A seam)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from soccer_pass.cv import (
    PITCH_KEYPOINTS_CANONICAL,
    BallTrackFilter,
    BroadcastClipResult,
    CausalKinematicsTracker,
    ClipTeamClassifier,
    FrameCVOverlayData,
    PitchCalibrator,
    PossessionTracker,
    assign_goalkeeper_team,
    compute_camera_polygon,
    extract_jersey_sample,
    infer_attacking_directions,
    load_broadcast_tracks,
    project_points,
    render_broadcast_overlay,
    save_broadcast_tracks,
    world_to_image,
)
from soccer_pass.model import predict_pass_options
from soccer_pass.schema import BallState, FrameState, PlayerState, TeamVisualStyle
from soccer_pass.viz import render_frame


def _make_synthetic_broadcast_homography(width: int = 1920, height: int = 1080) -> np.ndarray:
    """Create a realistic broadcast camera pixel -> canonical pitch homography H.

    Maps 4 canonical pitch corners to a perspective trapezoid inside the broadcast image:
      - Far touchline (+34m) is higher in the image (smaller v) and foreshortened
      - Near touchline (-34m) is lower in the image (larger v) and wider
    """
    world_quad = np.array(
        [
            [-40.0, +34.0],  # far-left
            [+40.0, +34.0],  # far-right
            [+40.0, -34.0],  # near-right
            [-40.0, -34.0],  # near-left
        ],
        dtype=np.float64,
    )
    img_quad = np.array(
        [
            [width * 0.18, height * 0.28],  # far-left
            [width * 0.82, height * 0.28],  # far-right
            [width * 0.96, height * 0.90],  # near-right
            [width * 0.04, height * 0.90],  # near-left
        ],
        dtype=np.float64,
    )
    H, _ = cv2.findHomography(img_quad, world_quad, method=0)
    assert H is not None
    return H


def test_homography_canonical_convention_and_roundtrip() -> None:
    """Verify FIFA 32-keypoint layout, RANSAC outlier rejection, round-trip & FOV polygon."""
    assert PITCH_KEYPOINTS_CANONICAL.shape == (32, 2)
    # Top/far touchline is +34.0m, bottom/near touchline is -34.0m
    assert PITCH_KEYPOINTS_CANONICAL[0, 1] == 34.0
    assert PITCH_KEYPOINTS_CANONICAL[5, 1] == -34.0
    assert PITCH_KEYPOINTS_CANONICAL[13, 0] == 0.0 and PITCH_KEYPOINTS_CANONICAL[13, 1] == 34.0
    assert PITCH_KEYPOINTS_CANONICAL[16, 0] == 0.0 and PITCH_KEYPOINTS_CANONICAL[16, 1] == -34.0
    # Penalty arc intersections at x = +-36.0m, y = +-sqrt(9.15^2 - 5.5^2)
    expected_arc_y = math.sqrt(9.15**2 - 5.5**2)
    assert math.isclose(PITCH_KEYPOINTS_CANONICAL[10, 0], -36.0, abs_tol=1e-6)
    assert math.isclose(PITCH_KEYPOINTS_CANONICAL[10, 1], expected_arc_y, abs_tol=1e-6)
    assert math.isclose(PITCH_KEYPOINTS_CANONICAL[18, 0], 36.0, abs_tol=1e-6)
    assert math.isclose(PITCH_KEYPOINTS_CANONICAL[19, 1], -expected_arc_y, abs_tol=1e-6)

    W, H_px = 1920, 1080
    H_true = _make_synthetic_broadcast_homography(W, H_px)

    # Project all 32 keypoints into image space and pick visible ones
    kps_px = world_to_image(H_true, PITCH_KEYPOINTS_CANONICAL)
    visible = (
        (kps_px[:, 0] > 10)
        & (kps_px[:, 0] < W - 10)
        & (kps_px[:, 1] > 10)
        & (kps_px[:, 1] < H_px - 10)
    )
    assert int(visible.sum()) >= 8

    rng = np.random.default_rng(7)
    noisy_xy = np.zeros((32, 2), dtype=np.float32)
    kp_conf = np.zeros(32, dtype=np.float32)
    noisy_xy[visible] = (kps_px[visible] + rng.normal(0.0, 1.2, size=(int(visible.sum()), 2))).astype(np.float32)
    kp_conf[visible] = 0.92

    # Inject 2 gross outliers to test RANSAC robustness
    vis_indices = np.where(visible)[0]
    noisy_xy[vis_indices[0]] += np.array([260.0, -180.0], dtype=np.float32)
    noisy_xy[vis_indices[1]] += np.array([-220.0, 150.0], dtype=np.float32)

    cal = PitchCalibrator(W, H_px)
    res = cal.update(noisy_xy, kp_conf)
    assert res.homography is not None
    assert res.source == "keypoints"
    assert res.reproj_error_m < 0.35

    # Round-trip test on arbitrary on-pitch points
    test_world = np.array([[0.0, 0.0], [-20.0, 12.0], [18.5, -15.0]], dtype=np.float64)
    test_px = world_to_image(res.homography, test_world)
    recovered_world = project_points(res.homography, test_px)
    assert np.allclose(test_world, recovered_world, atol=1e-4)

    # Verify accuracy against ground-truth H_true
    true_px = world_to_image(H_true, test_world)
    est_world = project_points(res.homography, true_px)
    assert float(np.max(np.linalg.norm(est_world - test_world, axis=1))) < 0.45

    # Verify camera FOV polygon stays strictly within canonical pitch bounds
    poly = compute_camera_polygon(res.homography, W, H_px)
    assert poly is not None and len(poly) >= 3
    for px, py in poly:
        assert -52.51 <= px <= 52.51
        assert -34.01 <= py <= 34.01


def _make_synthetic_player_frame(
    jersey_bgr: tuple[int, int, int],
    *,
    shorts_bgr: tuple[int, int, int] | None = None,
    back_number_bgr: tuple[int, int, int] | None = None,
    back_number_coverage: float = 0.0,
    grass_bgr: tuple[int, int, int] = (48, 128, 56),
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Build a synthetic green-turf frame containing one player with optional shorts & back number."""
    img = np.full((200, 200, 3), grass_bgr, dtype=np.uint8)
    # Player bbox is (60, 40, 120, 160): bw=60, bh=120
    # Torso: y in [59..102] (0.16..0.52), shorts: y in [102..129] (0.52..0.74)
    img[58:104, 72:108] = jersey_bgr
    img[104:132, 74:106] = shorts_bgr if shorts_bgr is not None else jersey_bgr
    if back_number_bgr is not None and back_number_coverage > 0.0:
        # Draw a large centered bright back number block inside the upper torso
        h_t, w_t = 104 - 58, 108 - 72
        scale = math.sqrt(min(0.85, max(0.05, back_number_coverage)))
        nh = max(4, int(round(h_t * scale)))
        nw = max(4, int(round(w_t * scale)))
        y0 = 58 + (h_t - nh) // 2
        x0 = 72 + (w_t - nw) // 2
        img[y0 : y0 + nh, x0 : x0 + nw] = back_number_bgr
    return img, (60.0, 40.0, 120.0, 160.0)


def test_dark_kit_large_white_back_number_never_flips_team() -> None:
    """Regression test: dark jerseys with large bright white back numbers stay rock-solid."""
    white_img, bbox = _make_synthetic_player_frame((240, 245, 248))
    # Dark charcoal-navy under stadium bounce light (low V, slight green/teal cast)
    dark_front_img, _ = _make_synthetic_player_frame((58, 66, 48))
    # Same dark player turned away showing a large white back number (52% of torso area)
    dark_back_img, _ = _make_synthetic_player_frame(
        (58, 66, 48),
        shorts_bgr=(54, 62, 46),
        back_number_bgr=(245, 248, 250),
        back_number_coverage=0.52,
    )
    # Extreme transient occlusion/glare frame (entire torso bleached white, dark shorts)
    extreme_glare_img, _ = _make_synthetic_player_frame(
        (242, 244, 246),
        shorts_bgr=(54, 62, 46),
    )

    samples = []
    # 5 white tracks (1..5) and 5 dark tracks (6..10) over 80 frames
    for fid in range(80):
        for tid in range(1, 6):
            s = extract_jersey_sample(white_img, bbox, tid, frame_id=fid)
            assert s is not None
            samples.append(s)
        for tid in range(6, 11):
            if tid == 9 and 20 <= fid < 50:
                # Track 9 turns away for 30 frames showing a huge white back number
                img = dark_back_img
            elif tid == 10 and 30 <= fid < 52:
                # Track 10 suffers a 22-frame temporary mid-clip glare/occlusion island
                img = extreme_glare_img
            else:
                img = dark_front_img
            s = extract_jersey_sample(img, bbox, tid, frame_id=fid)
            assert s is not None
            samples.append(s)

    clf = ClipTeamClassifier(team_names=("team_0", "team_1"))
    clf.fit(samples)

    # Every white track stays team_0 and every dark track (including 9 & 10) stays team_1
    # across ALL 80 frames with ZERO flips.
    for fid in range(80):
        for tid in range(1, 6):
            assert clf.predict_track(tid, frame_id=fid) == "team_0"
        for tid in range(6, 11):
            assert clf.predict_track(tid, frame_id=fid) == "team_1"

    # Even an out-of-sample single back-view crop classifies directly into the dark cluster
    back_sample = extract_jersey_sample(dark_back_img, bbox, 999, frame_id=0)
    assert back_sample is not None
    assert clf.predict_track(999, sample=back_sample) == "team_1"


def test_clip_team_classifier_consistency_and_id_swap_recovery() -> None:
    """Verify grass-masked jersey clustering separates kits cleanly and handles ID swaps."""
    white_img, bbox = _make_synthetic_player_frame((240, 245, 248))  # BGR white
    navy_img, _ = _make_synthetic_player_frame((95, 50, 32))         # BGR dark navy

    samples = []
    # 5 white-kit tracks (1..5) and 5 navy-kit tracks (6..10) over 10 frames
    for fid in range(10):
        for tid in range(1, 6):
            s = extract_jersey_sample(white_img, bbox, tid, frame_id=fid)
            assert s is not None
            samples.append(s)
        for tid in range(6, 11):
            s = extract_jersey_sample(navy_img, bbox, tid, frame_id=fid)
            assert s is not None
            samples.append(s)

    # Simulate ByteTrack ID swap on track 3 after frame 30 (now wearing navy)
    for fid in range(30, 45):
        s = extract_jersey_sample(navy_img, bbox, 3, frame_id=fid)
        assert s is not None
        samples.append(s)

    clf = ClipTeamClassifier(team_names=("team_0", "team_1"))
    clf.fit(samples)

    # White tracks (brighter) -> team_0, Navy tracks -> team_1
    for tid in (1, 2, 4, 5):
        assert clf.predict_track(tid, frame_id=5) == "team_0"
    for tid in (6, 7, 8, 9, 10):
        assert clf.predict_track(tid, frame_id=5) == "team_1"

    # Track 3 self-corrects from team_0 (early) -> team_1 (after ID swap)
    assert clf.predict_track(3, frame_id=5) == "team_0"
    assert clf.predict_track(3, frame_id=40) == "team_1"

    # Visual styles are generated and visually distinct
    assert "team_0" in clf.team_styles and "team_1" in clf.team_styles
    assert clf.team_styles["team_0"].primary_color != clf.team_styles["team_1"].primary_color

    # Goalkeeper assignment matches defending half
    dirs = {"team_0": "right_to_left", "team_1": "left_to_right"}
    assert assign_goalkeeper_team(-48.0, dirs) == "team_1"
    assert assign_goalkeeper_team(+48.0, dirs) == "team_0"


def test_causal_kinematics_and_ball_short_gap_interpolation() -> None:
    """Verify causal velocity accuracy, speed clamping, spike rejection & gap interpolation."""
    kin = CausalKinematicsTracker(fps=25.0, window_sec=0.40, pos_ema_alpha=1.0)
    vx_last = vy_last = 0.0
    for fid in range(15):
        t = fid / 25.0
        _, _, vx_last, vy_last = kin.update(1, fid, 4.0 * t, -2.5 * t)
    assert math.isclose(vx_last, 4.0, abs_tol=0.15)
    assert math.isclose(vy_last, -2.5, abs_tol=0.15)

    # Speed cap check
    kin_fast = CausalKinematicsTracker(fps=25.0, pos_ema_alpha=1.0, max_speed=12.5)
    for fid in range(8):
        _, _, vx_f, vy_f = kin_fast.update(2, fid, fid * 1.2, 0.0)  # 30 m/s raw
    assert math.hypot(vx_f, vy_f) <= 12.5 + 1e-6

    # Ball short-gap interpolation & outlier spike rejection
    cands: list[list[tuple[float, float, float]]] = []
    for fid in range(20):
        x = float(fid) * 0.5
        if fid in (7, 8, 9, 10):
            cands.append([])  # 4-frame occlusion gap
        elif fid == 14:
            # 1-frame teleportation spike (stadium sign false positive)
            cands.append([(40.0, 28.0, 0.95)])
        else:
            cands.append([(x, 1.0, 0.85)])

    bf = BallTrackFilter(fps=25.0, max_interp_gap_sec=0.5)
    tracked = bf.filter_and_interpolate(cands)
    assert len(tracked) == 20
    # Gap frames 7..10 must be smoothly interpolated
    for fid in (7, 8, 9, 10):
        assert tracked[fid] is not None
        assert tracked[fid][4] is False  # is_observed=False
        assert abs(tracked[fid][0] - fid * 0.5) < 0.8
    # Spike at frame 14 must be rejected / interpolated near true x=7.0 (not 40.0)
    assert tracked[14] is not None
    assert abs(tracked[14][0] - 7.0) < 1.0


def test_possession_debouncer_and_pass_detection() -> None:
    """Verify hysteresis ignores 1-frame duels and accurately detects same-team passes."""
    tracker = PossessionTracker(fps=25.0, min_acquire_frames=3, min_pass_distance_m=3.5)

    def make_players(b_x: float) -> list[PlayerState]:
        return [
            PlayerState(id=1, team="team_0", x=-5.0, y=0.0),
            PlayerState(id=2, team="team_0", x=10.0, y=4.0),
            PlayerState(id=99, team="team_1", x=-3.5, y=0.2),  # nearby pressing opponent
        ]

    detected_events = []
    carriers = []

    # Frames 0..9: Player 1 holds ball at (-5, 0)
    for fid in range(10):
        # Frame 6: 1-frame noisy ball jump toward opponent 99 -> must NOT steal possession
        bx, by = (-3.6, 0.2) if fid == 6 else (-4.8, 0.0)
        cid, ev = tracker.update(fid, make_players(bx), BallState(x=bx, y=by))
        carriers.append(cid)
        if ev:
            detected_events.append(ev)

    assert carriers[4] == 1
    assert carriers[6] == 1  # debounced against 1-frame noise

    # Frames 10..21: Ball travels across 15m from Player 1 to Teammate 2
    for step, fid in enumerate(range(10, 22)):
        t = (step + 1) / 12.0
        bx = -5.0 + t * 15.0
        by = 0.0 + t * 4.0
        cid, ev = tracker.update(fid, make_players(bx), BallState(x=bx, y=by, vx=18.0, vy=5.0))
        if ev:
            detected_events.append(ev)

    # Frames 22..29: Teammate 2 controls ball at (10, 4)
    for fid in range(22, 30):
        cid, ev = tracker.update(fid, make_players(10.0), BallState(x=9.8, y=4.0, vx=0.5, vy=0.0))
        carriers.append(cid)
        if ev:
            detected_events.append(ev)

    assert carriers[-1] == 2
    assert len(detected_events) == 1
    ev = detected_events[0]
    assert ev.passer_id == 1 and ev.receiver_id == 2
    assert ev.team == "team_0"
    assert ev.distance_m > 14.0

    # Attacking direction inference checks
    dirs_auto = infer_attacking_directions(
        ("team_0", "team_1"),
        outfield_x_by_team={"team_0": [10.0, 15.0], "team_1": [-12.0, -8.0]},
    )
    assert dirs_auto == {"team_0": "right_to_left", "team_1": "left_to_right"}
    dirs_override = infer_attacking_directions(
        ("team_0", "team_1"),
        outfield_x_by_team={"team_0": [10.0], "team_1": [-10.0]},
        override_team0_dir="left_to_right",
    )
    assert dirs_override == {"team_0": "left_to_right", "team_1": "right_to_left"}


def test_broadcast_framestate_seam_with_part_a_inference_and_renderer(tmp_path: Path) -> None:
    """End-to-end seam test: Broadcast JSONL -> Part A predict_pass_options & render_frame."""
    H = _make_synthetic_broadcast_homography(1280, 720)
    poly = compute_camera_polygon(H, 1280, 720)

    # Variable broadcast visibility: 5 visible teammates + 4 visible opponents, right_to_left
    players = [
        PlayerState(id=10, team="team_0", x=18.0, y=-6.0, vx=-2.2, vy=0.8),
        PlayerState(id=11, team="team_0", x=6.0, y=-12.0, vx=-3.0, vy=0.2),
        PlayerState(id=12, team="team_0", x=8.0, y=5.0, vx=-1.5, vy=-0.5),
        PlayerState(id=13, team="team_0", x=24.0, y=14.0, vx=-0.5, vy=0.1),
        PlayerState(id=14, team="team_0", x=-4.0, y=-2.0, vx=-4.0, vy=0.0),
        PlayerState(id=21, team="team_1", x=12.0, y=-7.0, vx=1.2, vy=0.3),
        PlayerState(id=22, team="team_1", x=10.0, y=1.0, vx=0.8, vy=-0.4),
        PlayerState(id=23, team="team_1", x=2.0, y=-10.0, vx=1.5, vy=0.1),
        PlayerState(id=24, team="team_1", x=-2.0, y=6.0, vx=0.2, vy=0.0),
    ]
    fs = FrameState(
        frame_id=42,
        timestamp=1.68,
        players=players,
        ball=BallState(x=17.6, y=-5.8, vx=-2.0, vy=0.6),
        carrier_id=10,
        attacking_direction="right_to_left",
        match_id="synthetic_broadcast",
        camera_polygon=poly,
    )
    styles = {
        "team_0": TeamVisualStyle("team_0", "White Kit", "WHT", "#F8FAFC", "#0F172A", "#1E293B"),
        "team_1": TeamVisualStyle("team_1", "Blue Kit", "BLU", "#2563EB", "#FFFFFF", "#FFFFFF"),
    }
    ov = FrameCVOverlayData(
        frame_id=42,
        homography=H.tolist(),
        calibration_source="keypoints",
        n_keypoints=10,
        reproj_error_m=0.25,
        player_bboxes={str(p.id): (500.0, 300.0, 536.0, 385.0) for p in players},
        ball_px=(525.0, 380.0),
    )

    clip = BroadcastClipResult(
        video_path=Path("synthetic.mp4"),
        fps=25.0,
        frame_width=1280,
        frame_height=720,
        start_frame=42,
        frames=[fs],
        overlays=[ov],
        team_styles=styles,
        team_attacking_dirs={"team_0": "right_to_left", "team_1": "left_to_right"},
        detected_passes=[],
    )

    # Round-trip JSONL persistence
    jsonl_path = tmp_path / "tracks.jsonl"
    save_broadcast_tracks(clip, jsonl_path)
    loaded = load_broadcast_tracks(jsonl_path)
    assert len(loaded.frames) == 1
    fs_loaded = loaded.frames[0]
    assert fs_loaded.carrier_id == 10
    assert fs_loaded.attacking_direction == "right_to_left"
    assert len(fs_loaded.players) == 9

    # Direct Part A inference check
    probs = predict_pass_options(fs_loaded)
    assert set(probs.keys()) == {11, 12, 13, 14}
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-5)
    assert all(0.0 <= v <= 1.0 for v in probs.values())

    # Direct Part A 2D radar + Part B broadcast overlay rendering check
    radar_img = render_frame(fs_loaded, probs, team_styles=loaded.team_styles)
    assert radar_img.dtype == np.uint8 and radar_img.ndim == 3 and radar_img.shape[2] == 3

    dummy_rgb = np.full((720, 1280, 3), (38, 110, 54), dtype=np.uint8)
    bcast_img = render_broadcast_overlay(
        dummy_rgb,
        fs_loaded,
        loaded.overlays[0],
        probs,
        loaded.team_styles,
        src_width=1280,
        src_height=720,
        show_broadcast_arcs=True,
        debug_overlays=True,
    )
    assert bcast_img.shape == (720, 1280, 3) and bcast_img.dtype == np.uint8
