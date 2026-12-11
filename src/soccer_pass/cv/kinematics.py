"""Causal kinematics (position smoothing + trailing OLS velocities) and ball Kalman tracker."""

from __future__ import annotations

from collections import deque

import numpy as np

from soccer_pass.schema import PlayerId

MAX_PLAYER_SPEED_MPS = 12.5
MAX_BALL_SPEED_MPS = 40.0


class CausalKinematicsTracker:
    """Strictly causal world-coordinate position smoother and trailing-OLS velocity estimator.

    Matches Part A's strictly causal velocity convention (`_CausalVelocityTracker`
    in `soccer_pass.data.skillcorner`): uses only frames <= current frame over a
    ~0.40s trailing window and caps speeds at realistic physical limits.
    """

    def __init__(
        self,
        *,
        fps: float = 25.0,
        window_sec: float = 0.40,
        pos_ema_alpha: float = 0.55,
        max_speed: float = MAX_PLAYER_SPEED_MPS,
        max_gap_sec: float = 0.35,
    ) -> None:
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.window_frames = max(3, int(round(window_sec * self.fps)))
        self.pos_ema_alpha = float(pos_ema_alpha)
        self.max_speed = float(max_speed)
        self.max_gap_frames = max(2, int(round(max_gap_sec * self.fps)))
        self._hist: dict[PlayerId, deque[tuple[int, float, float]]] = {}

    def reset(self) -> None:
        self._hist.clear()

    def update(
        self,
        entity_id: PlayerId,
        frame_id: int,
        raw_x: float,
        raw_y: float,
    ) -> tuple[float, float, float, float]:
        """Return causally smoothed (x, y, vx, vy) for `entity_id` at `frame_id`."""
        q = self._hist.get(entity_id)
        if q is None:
            q = deque(maxlen=self.window_frames)
            self._hist[entity_id] = q
        elif q and (frame_id - q[-1][0] > self.max_gap_frames or frame_id <= q[-1][0]):
            q.clear()

        if q:
            prev_f, prev_x, prev_y = q[-1]
            # Reject single-frame teleportation glitches (> max_speed * 2.5 * dt)
            dt_step = max(self.dt, (frame_id - prev_f) * self.dt)
            jump = float(np.hypot(raw_x - prev_x, raw_y - prev_y))
            if jump > self.max_speed * 2.8 * dt_step + 2.5:
                # Track jumped unrealistically (likely ID switch): reset history
                q.clear()
                sx, sy = raw_x, raw_y
            else:
                a = self.pos_ema_alpha
                sx = a * raw_x + (1.0 - a) * prev_x
                sy = a * raw_y + (1.0 - a) * prev_y
        else:
            sx, sy = raw_x, raw_y

        q.append((frame_id, sx, sy))
        n = len(q)
        if n < 2:
            return sx, sy, 0.0, 0.0

        t0 = q[0][0]
        ts = np.fromiter(((item[0] - t0) * self.dt for item in q), dtype=np.float64, count=n)
        xs = np.fromiter((item[1] for item in q), dtype=np.float64, count=n)
        ys = np.fromiter((item[2] for item in q), dtype=np.float64, count=n)

        t_mean = ts.mean()
        dt_vec = ts - t_mean
        denom = float(np.dot(dt_vec, dt_vec))
        if denom <= 1e-9:
            return sx, sy, 0.0, 0.0

        vx = float(np.dot(dt_vec, xs - xs.mean()) / denom)
        vy = float(np.dot(dt_vec, ys - ys.mean()) / denom)

        speed = (vx * vx + vy * vy) ** 0.5
        if speed > self.max_speed:
            scale = self.max_speed / speed
            vx *= scale
            vy *= scale
        return sx, sy, vx, vy


class BallTrackFilter:
    """Robust world-space ball tracker with outlier gating and short-gap interpolation.

    Steps across a clip:
      1. Selects the most kinematically consistent candidate ball detection per frame
         (rejecting stationary false positives like stadium logos or white socks).
      2. Linearly/smoothly interpolates short missing-ball gaps (`<= max_gap_frames`)
         so possession attribution and ball trails remain continuous through brief occlusions.
      3. Computes strictly causal ball velocities via `CausalKinematicsTracker`.
    """

    def __init__(
        self,
        *,
        fps: float = 25.0,
        max_ball_speed_mps: float = MAX_BALL_SPEED_MPS,
        max_interp_gap_sec: float = 0.65,
    ) -> None:
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.max_ball_speed_mps = float(max_ball_speed_mps)
        self.max_interp_gap_frames = max(2, int(round(max_interp_gap_sec * self.fps)))

    def filter_and_interpolate(
        self,
        frame_candidates: list[list[tuple[float, float, float]]],
    ) -> list[tuple[float, float, float, float, bool] | None]:
        """Process per-frame ball candidates `[(x, y, conf), ...]`.

        Returns per-frame `(x, y, vx, vy, is_observed)` or `None` when unobserved
        for longer than `max_interp_gap_frames`.
        """
        n = len(frame_candidates)
        if n == 0:
            return []

        # Pass 1: Gate detections via kinematic plausibility against last confirmed ball
        selected: list[tuple[float, float] | None] = [None] * n
        last_pos: tuple[float, float] | None = None
        last_idx: int = -1

        for idx, cands in enumerate(frame_candidates):
            # Keep only on-pitch candidates with generous apron margin
            valid = [
                (x, y, c)
                for (x, y, c) in cands
                if -54.0 <= x <= 54.0 and -35.5 <= y <= 35.5
            ]
            if not valid:
                continue

            if last_pos is None:
                best = max(valid, key=lambda item: item[2])
                selected[idx] = (best[0], best[1])
                last_pos = (best[0], best[1])
                last_idx = idx
                continue

            gap = idx - last_idx
            max_jump = min(48.0, self.max_ball_speed_mps * (gap * self.dt) + 3.5)

            # Score each candidate by confidence minus normalized distance penalty
            feasible: list[tuple[float, float, float]] = []
            for x, y, c in valid:
                dist = float(np.hypot(x - last_pos[0], y - last_pos[1]))
                if dist <= max_jump:
                    score = c - 0.04 * (dist / max(1.0, max_jump))
                    feasible.append((score, x, y))

            if feasible:
                _, bx, by = max(feasible, key=lambda item: item[0])
                selected[idx] = (bx, by)
                last_pos = (bx, by)
                last_idx = idx
            elif gap > self.max_interp_gap_frames:
                # Re-acquire ball after long occlusion with highest-confidence detection
                best = max(valid, key=lambda item: item[2])
                if best[2] >= 0.30:
                    selected[idx] = (best[0], best[1])
                    last_pos = (best[0], best[1])
                    last_idx = idx

        # Pass 2: Remove isolated 1-frame spikes inconsistent with both neighbors
        for i in range(1, n - 1):
            cur = selected[i]
            prev = selected[i - 1]
            nxt = selected[i + 1]
            if cur is not None and prev is not None and nxt is not None:
                mid_x = 0.5 * (prev[0] + nxt[0])
                mid_y = 0.5 * (prev[1] + nxt[1])
                if np.hypot(cur[0] - mid_x, cur[1] - mid_y) > 4.5 and np.hypot(prev[0] - nxt[0], prev[1] - nxt[1]) < 4.0:
                    selected[i] = None

        # Pass 3: Short-gap linear interpolation across missed/occluded frames
        filled: list[tuple[float, float, bool] | None] = [
            (pt[0], pt[1], True) if pt is not None else None for pt in selected
        ]
        obs_indices = [i for i, pt in enumerate(selected) if pt is not None]
        for k in range(len(obs_indices) - 1):
            i0, i1 = obs_indices[k], obs_indices[k + 1]
            gap = i1 - i0
            if 1 < gap <= self.max_interp_gap_frames:
                p0 = selected[i0]
                p1 = selected[i1]
                assert p0 is not None and p1 is not None
                for j in range(i0 + 1, i1):
                    t = (j - i0) / float(gap)
                    filled[j] = (
                        p0[0] + t * (p1[0] - p0[0]),
                        p0[1] + t * (p1[1] - p0[1]),
                        False,
                    )

        # Pass 4: Strictly causal position smoothing & trailing OLS velocity
        kin = CausalKinematicsTracker(
            fps=self.fps,
            window_sec=0.32,
            pos_ema_alpha=0.72,
            max_speed=self.max_ball_speed_mps,
            max_gap_sec=0.45,
        )
        out: list[tuple[float, float, float, float, bool] | None] = []
        for idx, item in enumerate(filled):
            if item is None:
                out.append(None)
                continue
            rx, ry, is_obs = item
            sx, sy, vx, vy = kin.update("ball", idx, rx, ry)
            out.append((sx, sy, vx, vy, is_obs))
        return out
