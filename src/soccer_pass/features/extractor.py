"""Pure canonical FrameState -> candidate (passer, teammate) feature extractor.

Every feature is computed exclusively from the canonical 105m x 68m FrameState
after rotating the possessing team to attack left-to-right (+x). No external
provider-specific metadata (e.g., player roles, SkillCorner analytics) is used,
ensuring Part A and Part B (broadcast CV) share the exact same feature pipeline.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from soccer_pass.schema import (
    ATTACKING_GOAL_X,
    ATTACKING_GOAL_Y,
    DEFENDING_GOAL_X,
    DEFENDING_GOAL_Y,
    FrameState,
    HALF_GOAL_WIDTH,
    HALF_LENGTH,
    HALF_WIDTH,
    PENALTY_AREA_LENGTH,
    PENALTY_AREA_WIDTH,
    PlayerId,
    PlayerState,
)

DEFAULT_PASS_SPEED_MPS = 16.0
DEFAULT_DEF_SPEED_MPS = 6.5
MAX_DIST_CLIP = 40.0

FEATURE_NAMES: tuple[str, ...] = (
    # Group 1: Pass geometry & progression
    "pass_dist",
    "log_pass_dist",
    "dx",
    "dy",
    "abs_dy",
    "pass_angle",
    "cos_pass_angle",
    "abs_sin_pass_angle",
    "goal_dist_gain",
    "angle_to_carrier_vel",
    "carrier_speed",
    "ball_to_carrier_dist",
    # Group 2: Passing-lane openness & interception geometry
    "min_def_dist_to_lane",
    "min_def_lane_ratio",
    "min_def_angle_to_lane",
    "n_defs_in_corridor_3m",
    "n_defs_in_corridor_5m",
    "lane_def_closing_vel",
    "min_def_future_lane_dist",
    "pass_corridor_interception_margin",
    # Group 3: Pressure on ball carrier
    "carrier_nearest_def_dist",
    "carrier_second_def_dist",
    "carrier_nearest_def_closing_vel",
    "carrier_defs_within_5m",
    "carrier_defs_within_10m",
    "pressure_x_forward",
    # Group 4: Space around receiver & receiver movement
    "recv_nearest_def_dist",
    "recv_second_def_dist",
    "recv_nearest_def_closing_vel",
    "recv_defs_within_5m",
    "recv_defs_within_10m",
    "recv_future_space",
    "recv_space_gain",
    "recv_speed",
    "recv_vx",
    "recv_vy_abs",
    "recv_vel_toward_carrier",
    "recv_vel_toward_goal",
    "recv_local_teammate_dist",
    # Group 5: Pitch zone, sidelines, goal & line-breaking
    "carrier_x",
    "carrier_abs_y",
    "carrier_dist_to_goal",
    "carrier_dist_to_sideline",
    "recv_x",
    "recv_abs_y",
    "recv_dist_to_goal",
    "recv_dist_to_own_goal",
    "recv_dist_to_sideline",
    "recv_in_opp_box",
    "recv_angle_to_goal",
    "n_defs_bypassed",
    "n_defs_ahead_of_recv",
    "is_likely_offside",
    # Group 6: Within-frame relative competition (variable-N invariant)
    "rel_dist_rank",
    "dist_minus_min_dist",
    "dist_ratio_to_mean",
    "rel_space_rank",
    "rel_lane_rank",
    "rel_progress_rank",
    "n_visible_teammates",
    "n_visible_opponents",
)

NUM_FEATURES = len(FEATURE_NAMES)
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _percentile_ranks(values: np.ndarray, *, ascending: bool = True) -> np.ndarray:
    """Return [0, 1] percentile ranks handling ties cleanly for any N >= 1."""
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    order = np.argsort(values if ascending else -values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(n, dtype=np.float32) / float(n - 1)
    return ranks


def _goal_opening_angle(x: float, y: float) -> float:
    """Subtended angle (radians) of opponent goalposts from (x, y)."""
    dx = max(0.5, ATTACKING_GOAL_X - x)
    a1 = math.atan2(HALF_GOAL_WIDTH - y, dx)
    a2 = math.atan2(-HALF_GOAL_WIDTH - y, dx)
    return abs(a1 - a2)


def extract_candidate_features(
    frame_state: FrameState,
    *,
    detected_only: bool = False,
) -> tuple[list[PlayerId], np.ndarray]:
    """Extract a (N_candidates, NUM_FEATURES) float32 feature matrix from `frame_state`.

    Steps:
      1. Rotate the frame 180 deg if attacking right-to-left so attacking goal is (+52.5, 0).
      2. Gather candidate teammates (optionally restricted to `is_detected=True`) and opponents.
      3. Compute all geometric, passing-lane, pressure, space, zone, and relative features.

    Returns `(candidate_ids, X)` where `X` has shape `(len(candidate_ids), NUM_FEATURES)`.
    If no carrier or no candidate teammates are present, returns `([], empty (0, NUM_FEATURES))`.
    """
    fs = frame_state.normalized_left_to_right()
    carrier = fs.get_carrier()
    if carrier is None:
        return [], np.zeros((0, NUM_FEATURES), dtype=np.float32)

    teammates: list[PlayerState] = fs.get_teammates(detected_only=detected_only)
    if not teammates:
        return [], np.zeros((0, NUM_FEATURES), dtype=np.float32)

    opponents: list[PlayerState] = fs.get_opponents(detected_only=detected_only)
    n_cand = len(teammates)
    n_opp = len(opponents)

    cand_ids = [t.id for t in teammates]
    cx, cy = carrier.x, carrier.y
    cvx, cvy = carrier.vx, carrier.vy
    c_speed = math.hypot(cvx, cvy)
    c_goal_dist = math.hypot(ATTACKING_GOAL_X - cx, ATTACKING_GOAL_Y - cy)
    c_sideline = max(0.0, HALF_WIDTH - abs(cy))

    if fs.ball is not None:
        ball_to_carrier = min(MAX_DIST_CLIP, math.hypot(fs.ball.x - cx, fs.ball.y - cy))
    else:
        ball_to_carrier = 0.0

    # Arrayify teammates & opponents for vectorized geometry
    r_pos = np.array([[t.x, t.y] for t in teammates], dtype=np.float64)     # (N, 2)
    r_vel = np.array([[t.vx, t.vy] for t in teammates], dtype=np.float64)   # (N, 2)

    if n_opp > 0:
        o_pos = np.array([[o.x, o.y] for o in opponents], dtype=np.float64)  # (M, 2)
        o_vel = np.array([[o.vx, o.vy] for o in opponents], dtype=np.float64)
    else:
        o_pos = np.zeros((0, 2), dtype=np.float64)
        o_vel = np.zeros((0, 2), dtype=np.float64)

    # --- Group 3: Carrier pressure (computed once per frame) ---
    if n_opp > 0:
        c_to_o = o_pos - np.array([cx, cy])  # (M, 2)
        c_o_dists = np.hypot(c_to_o[:, 0], c_to_o[:, 1])
        order_c = np.argsort(c_o_dists)
        c_near1 = float(min(MAX_DIST_CLIP, c_o_dists[order_c[0]]))
        c_near2 = float(min(MAX_DIST_CLIP, c_o_dists[order_c[1]])) if n_opp >= 2 else MAX_DIST_CLIP

        # Closing velocity of nearest defender toward carrier (positive = approaching)
        d0 = c_o_dists[order_c[0]]
        if d0 > 1e-6:
            u_o_to_c = -c_to_o[order_c[0]] / d0
            rel_v = o_vel[order_c[0]] - np.array([cvx, cvy])
            c_near1_closing = float(np.dot(rel_v, u_o_to_c))
        else:
            c_near1_closing = 0.0

        c_defs_5m = float(np.sum(c_o_dists < 5.0))
        c_defs_10m = float(np.sum(c_o_dists < 10.0))
    else:
        c_o_dists = np.zeros(0, dtype=np.float64)
        c_near1 = MAX_DIST_CLIP
        c_near2 = MAX_DIST_CLIP
        c_near1_closing = 0.0
        c_defs_5m = 0.0
        c_defs_10m = 0.0

    # --- Group 1: Pass geometry (vectorized over N candidates) ---
    diff = r_pos - np.array([cx, cy])  # (N, 2)
    dx = diff[:, 0]
    dy = diff[:, 1]
    abs_dy = np.abs(dy)
    pass_dist = np.hypot(dx, dy)
    safe_dist = np.maximum(pass_dist, 1e-4)
    log_pass_dist = np.log1p(pass_dist)
    pass_angle = np.arctan2(dy, dx)
    cos_pass_angle = dx / safe_dist
    abs_sin_pass_angle = abs_dy / safe_dist

    r_goal_vec = np.array([ATTACKING_GOAL_X, ATTACKING_GOAL_Y]) - r_pos
    r_goal_dist = np.hypot(r_goal_vec[:, 0], r_goal_vec[:, 1])
    goal_dist_gain = c_goal_dist - r_goal_dist

    r_own_goal_dist = np.hypot(r_pos[:, 0] - DEFENDING_GOAL_X, r_pos[:, 1] - DEFENDING_GOAL_Y)

    if c_speed > 0.3:
        angle_to_carrier_vel = (dx * cvx + dy * cvy) / (safe_dist * c_speed)
    else:
        angle_to_carrier_vel = np.zeros(n_cand, dtype=np.float64)

    # --- Group 2: Passing-lane openness (vectorized N x M) ---
    min_def_dist_to_lane = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)
    min_def_angle_to_lane = np.full(n_cand, math.pi, dtype=np.float64)
    n_defs_in_3m = np.zeros(n_cand, dtype=np.float64)
    n_defs_in_5m = np.zeros(n_cand, dtype=np.float64)
    lane_def_closing_vel = np.zeros(n_cand, dtype=np.float64)
    min_def_future_lane_dist = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)
    interception_margin = np.full(n_cand, 3.0, dtype=np.float64)

    if n_opp > 0:
        # Vector from carrier to opponent: (1, M, 2); carrier to receiver: (N, 1, 2)
        co = o_pos[None, :, :] - np.array([cx, cy])[None, None, :]  # (1, M, 2)
        cr = diff[:, None, :]                                       # (N, 1, 2)
        cr_len2 = np.maximum(pass_dist * pass_dist, 1e-4)[:, None]  # (N, 1)

        # Projection parameter t along segment C -> R
        t_proj = np.sum(co * cr, axis=2) / cr_len2  # (N, M)
        t_clamped = np.clip(t_proj, 0.0, 1.0)
        closest_pt = np.array([cx, cy])[None, None, :] + t_clamped[:, :, None] * cr  # (N, M, 2)
        o_to_q = closest_pt - o_pos[None, :, :]  # vector from opponent to lane point (N, M, 2)
        perp_dist = np.hypot(o_to_q[:, :, 0], o_to_q[:, :, 1])  # (N, M)

        interior_mask = (t_proj > 0.05) & (t_proj < 0.95)
        masked_perp = np.where(interior_mask, perp_dist, MAX_DIST_CLIP)
        min_idx = np.argmin(masked_perp, axis=1)
        min_d = masked_perp[np.arange(n_cand), min_idx]
        min_def_dist_to_lane = np.minimum(MAX_DIST_CLIP, min_d)

        n_defs_in_3m = np.sum(interior_mask & (perp_dist < 3.0), axis=1).astype(np.float64)
        n_defs_in_5m = np.sum(interior_mask & (perp_dist < 5.0), axis=1).astype(np.float64)

        # Closing velocity of closest interior defender toward the passing lane
        for i in range(n_cand):
            j_def = int(min_idx[i])
            if interior_mask[i, j_def]:
                d_val = perp_dist[i, j_def]
                if d_val > 1e-5:
                    unit_to_lane = o_to_q[i, j_def] / d_val
                    lane_def_closing_vel[i] = float(np.dot(o_vel[j_def], unit_to_lane))

        # Angular cover shadow: angle between C->O and C->R for defenders in front of carrier & nearer than receiver
        c_o_safe = np.maximum(c_o_dists[None, :], 1e-4)  # (1, M)
        cos_ang = np.sum(co * cr, axis=2) / (c_o_safe * safe_dist[:, None])
        cos_ang = np.clip(cos_ang, -1.0, 1.0)
        ang = np.arccos(cos_ang)  # (N, M) in [0, pi]
        shadow_mask = (t_proj > 0.0) & (c_o_dists[None, :] < pass_dist[:, None] + 2.0)
        masked_ang = np.where(shadow_mask, ang, math.pi)
        min_def_angle_to_lane = np.min(masked_ang, axis=1)

        # Dynamic future lane openness at pass midpoint tau_mid
        tau_flight = np.clip(pass_dist / DEFAULT_PASS_SPEED_MPS, 0.25, 1.4)  # (N,)
        tau_mid = np.clip(0.5 * tau_flight, 0.15, 0.80)                      # (N,)

        r_fut = r_pos + tau_flight[:, None] * r_vel                          # (N, 2)
        cr_fut = r_fut - np.array([cx, cy])[None, :]                         # (N, 2)
        cr_fut_len2 = np.maximum(np.sum(cr_fut * cr_fut, axis=1), 1e-4)[:, None]  # (N, 1)

        o_fut = o_pos[None, :, :] + tau_mid[:, None, None] * o_vel[None, :, :]  # (N, M, 2)
        co_fut = o_fut - np.array([cx, cy])[None, None, :]
        t_fut = np.sum(co_fut * cr_fut[:, None, :], axis=2) / cr_fut_len2
        t_fut_c = np.clip(t_fut, 0.0, 1.0)
        q_fut = np.array([cx, cy])[None, None, :] + t_fut_c[:, :, None] * cr_fut[:, None, :]
        fut_perp = np.hypot(o_fut[:, :, 0] - q_fut[:, :, 0], o_fut[:, :, 1] - q_fut[:, :, 1])
        fut_mask = (t_fut > 0.05) & (t_fut < 0.95)
        min_def_future_lane_dist = np.minimum(
            MAX_DIST_CLIP, np.min(np.where(fut_mask, fut_perp, MAX_DIST_CLIP), axis=1)
        )

        # Interception time margin: t_def_to_lane - t_ball_to_proj (positive = safe pass)
        ball_t = (t_clamped * pass_dist[:, None]) / DEFAULT_PASS_SPEED_MPS
        # Effective defender closing speed toward lane point
        safe_perp = np.maximum(perp_dist, 1e-4)
        u_lane = o_to_q / safe_perp[:, :, None]
        v_closing = np.sum(o_vel[None, :, :] * u_lane, axis=2)
        eff_def_speed = np.clip(DEFAULT_DEF_SPEED_MPS + 0.35 * v_closing, 3.0, 10.0)
        def_t = perp_dist / eff_def_speed
        margin_mat = np.where(interior_mask, def_t - ball_t, 3.0)
        interception_margin = np.clip(np.min(margin_mat, axis=1), -2.5, 3.0)

    min_def_lane_ratio = min_def_dist_to_lane / (pass_dist + 1.0)

    # --- Group 4: Space around receiver & receiver movement ---
    recv_near1 = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)
    recv_near2 = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)
    recv_near1_closing = np.zeros(n_cand, dtype=np.float64)
    recv_defs_5m = np.zeros(n_cand, dtype=np.float64)
    recv_defs_10m = np.zeros(n_cand, dtype=np.float64)
    recv_future_space = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)

    tau_arrival = np.clip(pass_dist / DEFAULT_PASS_SPEED_MPS, 0.25, 1.2)  # (N,)
    if n_opp > 0:
        ro = o_pos[None, :, :] - r_pos[:, None, :]  # (N, M, 2)
        ro_dists = np.hypot(ro[:, :, 0], ro[:, :, 1])
        order_ro = np.argsort(ro_dists, axis=1)
        idx_rows = np.arange(n_cand)
        nearest_j = order_ro[:, 0]
        recv_near1 = np.minimum(MAX_DIST_CLIP, ro_dists[idx_rows, nearest_j])
        if n_opp >= 2:
            recv_near2 = np.minimum(MAX_DIST_CLIP, ro_dists[idx_rows, order_ro[:, 1]])

        for i in range(n_cand):
            j_def = int(nearest_j[i])
            d_val = ro_dists[i, j_def]
            if d_val > 1e-5:
                u_o_to_r = -ro[i, j_def] / d_val
                rel_v = o_vel[j_def] - r_vel[i]
                recv_near1_closing[i] = float(np.dot(rel_v, u_o_to_r))

        recv_defs_5m = np.sum(ro_dists < 5.0, axis=1).astype(np.float64)
        recv_defs_10m = np.sum(ro_dists < 10.0, axis=1).astype(np.float64)

        # Future space at estimated ball arrival time
        r_arr = r_pos + tau_arrival[:, None] * r_vel
        o_arr = o_pos[None, :, :] + tau_arrival[:, None, None] * o_vel[None, :, :]
        arr_dists = np.hypot(
            o_arr[:, :, 0] - r_arr[:, None, 0],
            o_arr[:, :, 1] - r_arr[:, None, 1],
        )
        recv_future_space = np.minimum(MAX_DIST_CLIP, np.min(arr_dists, axis=1))

    recv_space_gain = recv_future_space - recv_near1
    recv_speed = np.hypot(r_vel[:, 0], r_vel[:, 1])
    recv_vx = r_vel[:, 0]
    recv_vy_abs = np.abs(r_vel[:, 1])

    # Component of receiver velocity toward carrier (+ = checking to ball, - = running away)
    u_r_to_c = -diff / safe_dist[:, None]
    recv_vel_toward_carrier = np.sum(r_vel * u_r_to_c, axis=1)

    # Component of receiver velocity toward opponent goal
    u_r_to_g = r_goal_vec / np.maximum(r_goal_dist, 1e-4)[:, None]
    recv_vel_toward_goal = np.sum(r_vel * u_r_to_g, axis=1)

    # Distance to nearest other teammate (crowding indicator)
    if n_cand >= 2:
        rr = r_pos[:, None, :] - r_pos[None, :, :]
        rr_dists = np.hypot(rr[:, :, 0], rr[:, :, 1])
        np.fill_diagonal(rr_dists, MAX_DIST_CLIP)
        recv_local_tm_dist = np.minimum(MAX_DIST_CLIP, np.min(rr_dists, axis=1))
    else:
        recv_local_tm_dist = np.full(n_cand, MAX_DIST_CLIP, dtype=np.float64)

    # --- Group 5: Pitch zone, sidelines, goal & line-breaking ---
    recv_x = r_pos[:, 0]
    recv_abs_y = np.abs(r_pos[:, 1])
    recv_sideline = np.maximum(0.0, HALF_WIDTH - recv_abs_y)
    recv_in_opp_box = (
        (recv_x >= HALF_LENGTH - PENALTY_AREA_LENGTH) & (recv_abs_y <= PENALTY_AREA_WIDTH / 2.0)
    ).astype(np.float64)
    recv_angle_to_goal = np.array(
        [_goal_opening_angle(float(r_pos[i, 0]), float(r_pos[i, 1])) for i in range(n_cand)],
        dtype=np.float64,
    )

    if n_opp > 0:
        ox = o_pos[:, 0]  # (M,)
        # Defenders strictly between carrier_x and recv_x (signed by pass direction)
        fwd_bypassed = np.sum((ox[None, :] > cx) & (ox[None, :] < recv_x[:, None]), axis=1)
        bwd_bypassed = np.sum((ox[None, :] < cx) & (ox[None, :] > recv_x[:, None]), axis=1)
        n_defs_bypassed = np.where(dx >= 0, fwd_bypassed, -bwd_bypassed).astype(np.float64)
        n_defs_ahead_of_recv = np.sum(ox[None, :] >= recv_x[:, None] - 0.5, axis=1).astype(np.float64)
        # Approximate offside indicator (only meaningful if enough opponents visible)
        is_likely_offside = (
            (recv_x > 0.0) & (recv_x > cx) & (n_defs_ahead_of_recv < 2.0) & (n_opp >= 6)
        ).astype(np.float64)
    else:
        n_defs_bypassed = np.zeros(n_cand, dtype=np.float64)
        n_defs_ahead_of_recv = np.zeros(n_cand, dtype=np.float64)
        is_likely_offside = np.zeros(n_cand, dtype=np.float64)

    # --- Group 6: Within-frame relative competition features ---
    rel_dist_rank = _percentile_ranks(pass_dist, ascending=True)
    dist_minus_min = pass_dist - float(np.min(pass_dist))
    dist_ratio_mean = pass_dist / (float(np.mean(pass_dist)) + 1.0)
    rel_space_rank = _percentile_ranks(recv_near1, ascending=True)
    rel_lane_rank = _percentile_ranks(min_def_dist_to_lane, ascending=True)
    rel_progress_rank = _percentile_ranks(dx, ascending=True)

    # Assemble feature matrix matching FEATURE_NAMES order exactly
    X = np.empty((n_cand, NUM_FEATURES), dtype=np.float32)
    cols: Sequence[np.ndarray | float] = (
        # Group 1
        pass_dist,
        log_pass_dist,
        dx,
        dy,
        abs_dy,
        pass_angle,
        cos_pass_angle,
        abs_sin_pass_angle,
        goal_dist_gain,
        angle_to_carrier_vel,
        c_speed,
        ball_to_carrier,
        # Group 2
        min_def_dist_to_lane,
        min_def_lane_ratio,
        min_def_angle_to_lane,
        n_defs_in_3m,
        n_defs_in_5m,
        lane_def_closing_vel,
        min_def_future_lane_dist,
        interception_margin,
        # Group 3
        c_near1,
        c_near2,
        c_near1_closing,
        c_defs_5m,
        c_defs_10m,
        c_defs_5m * cos_pass_angle,
        # Group 4
        recv_near1,
        recv_near2,
        recv_near1_closing,
        recv_defs_5m,
        recv_defs_10m,
        recv_future_space,
        recv_space_gain,
        recv_speed,
        recv_vx,
        recv_vy_abs,
        recv_vel_toward_carrier,
        recv_vel_toward_goal,
        recv_local_tm_dist,
        # Group 5
        cx,
        abs(cy),
        c_goal_dist,
        c_sideline,
        recv_x,
        recv_abs_y,
        r_goal_dist,
        r_own_goal_dist,
        recv_sideline,
        recv_in_opp_box,
        recv_angle_to_goal,
        n_defs_bypassed,
        n_defs_ahead_of_recv,
        is_likely_offside,
        # Group 6
        rel_dist_rank,
        dist_minus_min,
        dist_ratio_mean,
        rel_space_rank,
        rel_lane_rank,
        rel_progress_rank,
        float(n_cand),
        float(n_opp),
    )

    assert len(cols) == NUM_FEATURES
    for j, val in enumerate(cols):
        X[:, j] = val

    # Defensive guard against NaN/Inf from noisy CV coordinates in Part B
    np.nan_to_num(X, copy=False, nan=0.0, posinf=MAX_DIST_CLIP, neginf=-MAX_DIST_CLIP)
    return cand_ids, X
