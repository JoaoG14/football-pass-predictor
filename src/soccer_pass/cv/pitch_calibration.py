"""Soccer pitch keypoint calibration, RANSAC homography & temporal stabilization.

Maps broadcast camera pixel coordinates (u, v) to Part A's canonical 105m x 68m
pitch coordinates:
    - Origin (0.0, 0.0) at center spot
    - x in [-52.5, +52.5] m (left goal line to right goal line)
    - y in [-34.0, +34.0] m (+y = top/far touchline, -y = bottom/near touchline)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from soccer_pass.schema.pitch import (
    CENTER_CIRCLE_RADIUS,
    GOAL_AREA_LENGTH,
    GOAL_AREA_WIDTH,
    HALF_LENGTH,
    HALF_WIDTH,
    PENALTY_ARC_RADIUS,
    PENALTY_AREA_LENGTH,
    PENALTY_AREA_WIDTH,
    PENALTY_SPOT_DIST,
)

# Exact y-offset where the penalty arc (R=9.15m around penalty spot at 11.0m)
# intersects the penalty box line (16.5m -> dx=5.5m): sqrt(9.15^2 - 5.5^2) = 7.3125m.
_PENALTY_ARC_BOX_Y: float = math.sqrt(
    PENALTY_ARC_RADIUS**2 - (PENALTY_AREA_LENGTH - PENALTY_SPOT_DIST) ** 2
)


def _build_canonical_32_keypoints() -> np.ndarray:
    """32-keypoint FIFA canonical pitch coordinates (meters) for YOLOv8-pose pitch models.

    Ordering matches `martinjolif/yolo-football-pitch-detection` and Roboflow's
    32-keypoint soccer pitch schema, mapped onto Part A's right-handed canonical
    105.0m x 68.0m pitch where +y points toward the top/far touchline.
    """
    hl = HALF_LENGTH                     # 52.5
    hw = HALF_WIDTH                      # 34.0
    pb_l = PENALTY_AREA_LENGTH           # 16.5
    pb_hy = PENALTY_AREA_WIDTH / 2.0     # 20.16
    gb_l = GOAL_AREA_LENGTH              # 5.5
    gb_hy = GOAL_AREA_WIDTH / 2.0        # 9.16
    ps = PENALTY_SPOT_DIST               # 11.0
    r_cc = CENTER_CIRCLE_RADIUS          # 9.15
    arc_y = _PENALTY_ARC_BOX_Y           # 7.3125

    pts = [
        # Left goal line (top -> bottom, indices 0..5)
        (-hl, +hw),           # 0: top-left corner
        (-hl, +pb_hy),        # 1: left penalty box top on goal line
        (-hl, +gb_hy),        # 2: left 6yd box top on goal line
        (-hl, -gb_hy),        # 3: left 6yd box bottom on goal line
        (-hl, -pb_hy),        # 4: left penalty box bottom on goal line
        (-hl, -hw),           # 5: bottom-left corner
        # Left 6yd box interior corners (6..7) & left penalty spot (8)
        (-hl + gb_l, +gb_hy),  # 6
        (-hl + gb_l, -gb_hy),  # 7
        (-hl + ps, 0.0),       # 8: left penalty spot
        # Left penalty box outer vertical line (top -> bottom, indices 9..12)
        (-hl + pb_l, +pb_hy),  # 9: top-right of left penalty box
        (-hl + pb_l, +arc_y),  # 10: top penalty-arc / box intersection
        (-hl + pb_l, -arc_y),  # 11: bottom penalty-arc / box intersection
        (-hl + pb_l, -pb_hy),  # 12: bottom-right of left penalty box
        # Halfway line (top -> bottom, indices 13..16)
        (0.0, +hw),           # 13: top halfway touchline
        (0.0, +r_cc),         # 14: center circle top
        (0.0, -r_cc),         # 15: center circle bottom
        (0.0, -hw),           # 16: bottom halfway touchline
        # Right penalty box inner vertical line (top -> bottom, indices 17..20)
        (+hl - pb_l, +pb_hy),  # 17: top-left of right penalty box
        (+hl - pb_l, +arc_y),  # 18: top penalty-arc / box intersection
        (+hl - pb_l, -arc_y),  # 19: bottom penalty-arc / box intersection
        (+hl - pb_l, -pb_hy),  # 20: bottom-left of right penalty box
        # Right penalty spot (21) & right 6yd box interior corners (22..23)
        (+hl - ps, 0.0),       # 21: right penalty spot
        (+hl - gb_l, +gb_hy),  # 22
        (+hl - gb_l, -gb_hy),  # 23
        # Right goal line (top -> bottom, indices 24..29)
        (+hl, +hw),           # 24: top-right corner
        (+hl, +pb_hy),        # 25: right penalty box top on goal line
        (+hl, +gb_hy),        # 26: right 6yd box top on goal line
        (+hl, -gb_hy),        # 27: right 6yd box bottom on goal line
        (+hl, -pb_hy),        # 28: right penalty box bottom on goal line
        (+hl, -hw),           # 29: bottom-right corner
        # Center circle horizontal extrema (30..31)
        (-r_cc, 0.0),         # 30: center circle left
        (+r_cc, 0.0),         # 31: center circle right
    ]
    return np.asarray(pts, dtype=np.float64)


PITCH_KEYPOINTS_CANONICAL: np.ndarray = _build_canonical_32_keypoints()

# Line segments in canonical pitch space for debug wireframe reprojection
PITCH_WIREFRAME_SEGMENTS: list[tuple[tuple[float, float], tuple[float, float]]] = [
    ((-HALF_LENGTH, HALF_WIDTH), (HALF_LENGTH, HALF_WIDTH)),
    ((-HALF_LENGTH, -HALF_WIDTH), (HALF_LENGTH, -HALF_WIDTH)),
    ((-HALF_LENGTH, HALF_WIDTH), (-HALF_LENGTH, -HALF_WIDTH)),
    ((HALF_LENGTH, HALF_WIDTH), (HALF_LENGTH, -HALF_WIDTH)),
    ((0.0, HALF_WIDTH), (0.0, -HALF_WIDTH)),
    # Left penalty & goal boxes
    ((-HALF_LENGTH, PENALTY_AREA_WIDTH / 2), (-HALF_LENGTH + PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH / 2)),
    ((-HALF_LENGTH, -PENALTY_AREA_WIDTH / 2), (-HALF_LENGTH + PENALTY_AREA_LENGTH, -PENALTY_AREA_WIDTH / 2)),
    ((-HALF_LENGTH + PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH / 2), (-HALF_LENGTH + PENALTY_AREA_LENGTH, -PENALTY_AREA_WIDTH / 2)),
    ((-HALF_LENGTH, GOAL_AREA_WIDTH / 2), (-HALF_LENGTH + GOAL_AREA_LENGTH, GOAL_AREA_WIDTH / 2)),
    ((-HALF_LENGTH, -GOAL_AREA_WIDTH / 2), (-HALF_LENGTH + GOAL_AREA_LENGTH, -GOAL_AREA_WIDTH / 2)),
    ((-HALF_LENGTH + GOAL_AREA_LENGTH, GOAL_AREA_WIDTH / 2), (-HALF_LENGTH + GOAL_AREA_LENGTH, -GOAL_AREA_WIDTH / 2)),
    # Right penalty & goal boxes
    ((HALF_LENGTH, PENALTY_AREA_WIDTH / 2), (HALF_LENGTH - PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH / 2)),
    ((HALF_LENGTH, -PENALTY_AREA_WIDTH / 2), (HALF_LENGTH - PENALTY_AREA_LENGTH, -PENALTY_AREA_WIDTH / 2)),
    ((HALF_LENGTH - PENALTY_AREA_LENGTH, PENALTY_AREA_WIDTH / 2), (HALF_LENGTH - PENALTY_AREA_LENGTH, -PENALTY_AREA_WIDTH / 2)),
    ((HALF_LENGTH, GOAL_AREA_WIDTH / 2), (HALF_LENGTH - GOAL_AREA_LENGTH, GOAL_AREA_WIDTH / 2)),
    ((HALF_LENGTH, -GOAL_AREA_WIDTH / 2), (HALF_LENGTH - GOAL_AREA_LENGTH, -GOAL_AREA_WIDTH / 2)),
    ((HALF_LENGTH - GOAL_AREA_LENGTH, GOAL_AREA_WIDTH / 2), (HALF_LENGTH - GOAL_AREA_LENGTH, -GOAL_AREA_WIDTH / 2)),
]


@dataclass(slots=True)
class CalibrationResult:
    """Per-frame homography calibration output."""

    homography: np.ndarray | None  # 3x3 pixel -> canonical world meters
    source: str                    # "keypoints", "optical_flow", "carry_over", "failed"
    n_keypoints: int
    n_inliers: int
    reproj_error_m: float
    camera_polygon: list[tuple[float, float]] | None = None


def project_points(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Project (N, 2) image pixels to (N, 2) canonical pitch meters using H."""
    pts = np.asarray(pts_px, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    orig_1d = pts.ndim == 1
    if orig_1d:
        pts = pts[None, :]
    hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=np.float64)], axis=1)
    proj = hom @ H.T
    denom = proj[:, 2:3]
    safe = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    out = proj[:, :2] / safe
    return out[0] if orig_1d else out


def world_to_image(H: np.ndarray, pts_world: np.ndarray) -> np.ndarray:
    """Project (N, 2) canonical pitch meters back to (N, 2) image pixels using H^-1."""
    H_inv = np.linalg.inv(H)
    return project_points(H_inv, pts_world)


def _sutherland_hodgman_clip(
    poly: list[tuple[float, float]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> list[tuple[float, float]]:
    """Clip a 2D polygon to an axis-aligned rectangle."""

    def clip_edge(
        pts: list[tuple[float, float]],
        inside_fn,
        intersect_fn,
    ) -> list[tuple[float, float]]:
        if not pts:
            return []
        out: list[tuple[float, float]] = []
        prev = pts[-1]
        prev_in = inside_fn(prev)
        for curr in pts:
            curr_in = inside_fn(curr)
            if curr_in:
                if not prev_in:
                    out.append(intersect_fn(prev, curr))
                out.append(curr)
            elif prev_in:
                out.append(intersect_fn(prev, curr))
            prev = curr
            prev_in = curr_in
        return out

    def lerp(p1: tuple[float, float], p2: tuple[float, float], t: float) -> tuple[float, float]:
        return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))

    pts = list(poly)
    pts = clip_edge(
        pts,
        lambda p: p[0] >= x_min,
        lambda a, b: lerp(a, b, (x_min - a[0]) / (b[0] - a[0] + 1e-12)),
    )
    pts = clip_edge(
        pts,
        lambda p: p[0] <= x_max,
        lambda a, b: lerp(a, b, (x_max - a[0]) / (b[0] - a[0] + 1e-12)),
    )
    pts = clip_edge(
        pts,
        lambda p: p[1] >= y_min,
        lambda a, b: lerp(a, b, (y_min - a[1]) / (b[1] - a[1] + 1e-12)),
    )
    pts = clip_edge(
        pts,
        lambda p: p[1] <= y_max,
        lambda a, b: lerp(a, b, (y_max - a[1]) / (b[1] - a[1] + 1e-12)),
    )
    return pts


def compute_camera_polygon(
    H: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> list[tuple[float, float]] | None:
    """Compute the broadcast camera's visible pitch FOV polygon in canonical meters.

    Clips the pitch rectangle against the image viewport in world space by
    reprojecting the pitch boundary into image space or projecting valid image
    rays below the camera horizon, then intersecting with the canonical pitch.
    """
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    # Sample a dense pitch grid perimeter + interior test via H_inv is super robust
    # against sky-horizon singularities (where upper image corners project behind camera).
    # Instead, clip the canonical pitch rectangle by the 4 image-frame half-planes!
    # A world point (x, y, 1) projects to (u, v) = (r0.p / r2.p, r1.p / r2.p) with r2.p > 0.
    # Normalize H_inv so center of pitch (0, 0) has positive depth, or pick visible anchor.
    center_world = project_points(H, np.array([[frame_width * 0.5, frame_height * 0.65]]))[0]
    test_h = H_inv @ np.array([center_world[0], center_world[1], 1.0])
    if test_h[2] < 0:
        H_inv = -H_inv

    r0, r1, r2 = H_inv[0], H_inv[1], H_inv[2]

    # Start with canonical pitch rectangle (CCW)
    poly: list[tuple[float, float]] = [
        (-HALF_LENGTH, -HALF_WIDTH),
        (HALF_LENGTH, -HALF_WIDTH),
        (HALF_LENGTH, HALF_WIDTH),
        (-HALF_LENGTH, HALF_WIDTH),
    ]

    # Half-planes in world homogeneous coords: a*x + b*y + c >= 0
    # 1) depth > 0:          r2 . p >= 1e-6
    # 2) u >= 0:             r0 . p >= 0
    # 3) u <= W:             (W*r2 - r0) . p >= 0
    # 4) v >= 0:             r1 . p >= 0
    # 5) v <= H:             (H*r2 - r1) . p >= 0
    half_planes = [
        r2 - np.array([0.0, 0.0, 1e-6]),
        r0,
        frame_width * r2 - r0,
        r1,
        frame_height * r2 - r1,
    ]

    for hp in half_planes:
        if len(poly) < 3:
            return None
        a, b, c = float(hp[0]), float(hp[1]), float(hp[2])
        new_poly: list[tuple[float, float]] = []
        prev = poly[-1]
        prev_val = a * prev[0] + b * prev[1] + c
        for curr in poly:
            curr_val = a * curr[0] + b * curr[1] + c
            if curr_val >= 0.0:
                if prev_val < 0.0:
                    denom = prev_val - curr_val
                    t = prev_val / denom if abs(denom) > 1e-12 else 0.0
                    new_poly.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
                new_poly.append(curr)
            elif prev_val >= 0.0:
                denom = prev_val - curr_val
                t = prev_val / denom if abs(denom) > 1e-12 else 0.0
                new_poly.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
            prev = curr
            prev_val = curr_val
        poly = new_poly

    if len(poly) < 3:
        return None
    return [(round(float(x), 3), round(float(y), 3)) for x, y in poly]


def _check_non_collinear(pts: np.ndarray, min_ratio: float = 0.06) -> bool:
    """Ensure 2D points span 2D area rather than lying nearly on a single line."""
    if len(pts) < 4:
        return False
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    if len(s) < 2 or s[0] < 1e-6:
        return False
    return float(s[1] / s[0]) >= min_ratio


def _is_homography_sane(
    H: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> bool:
    """Validate that a candidate pixel->world homography is physically plausible."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    if abs(np.linalg.det(H)) < 1e-12:
        return False

    # Check that lower-middle image anchor lands on/near the pitch and orientation
    # preserves standard broadcast layout: moving right in image -> +x world,
    # moving UP in image (smaller v) -> +y world (far touchline).
    cx, cy = frame_width * 0.5, frame_height * 0.62
    dx_px, dy_px = frame_width * 0.08, frame_height * 0.08
    anchors_px = np.array(
        [
            [cx, cy],
            [cx + dx_px, cy],
            [cx, cy - dy_px],  # UP in image -> should be +y in world
        ],
        dtype=np.float64,
    )
    w = project_points(H, anchors_px)
    if not np.all(np.isfinite(w)):
        return False

    # Center anchor should lie within generous pitch margin
    if abs(w[0, 0]) > 70.0 or abs(w[0, 1]) > 50.0:
        return False

    # Local Jacobian vectors in world meters
    vx = w[1] - w[0]  # moving right in pixels
    vy = w[2] - w[0]  # moving up in pixels
    if vx[0] <= 0.2:  # right in image must move toward +x
        return False
    if vy[1] <= 0.2:  # up in image must move toward +y
        return False

    # Sanity check physical scale (typical broadcast 8% frame width ~ 3m to 22m)
    scale_x = float(np.hypot(vx[0], vx[1]))
    scale_y = float(np.hypot(vy[0], vy[1]))
    if not (1.5 <= scale_x <= 35.0) or not (1.5 <= scale_y <= 35.0):
        return False

    return True


def _estimate_interframe_homography(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> np.ndarray | None:
    """Estimate H mapping curr_frame pixels -> prev_frame pixels via Lucas-Kanade optical flow."""
    h, w = prev_gray.shape[:2]
    # Focus on pitch area (middle-lower band where grass markings/stripes live)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[int(h * 0.18) : int(h * 0.90), int(w * 0.04) : int(w * 0.96)] = 255

    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=220,
        qualityLevel=0.015,
        minDistance=18,
        mask=mask,
    )
    if prev_pts is None or len(prev_pts) < 12:
        return None

    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        curr_gray,
        prev_pts,
        None,
        winSize=(21, 21),
        maxLevel=3,
    )
    if curr_pts is None or status is None:
        return None

    good = status.ravel() == 1
    if int(good.sum()) < 10:
        return None

    p_prev = prev_pts[good].reshape(-1, 2)
    p_curr = curr_pts[good].reshape(-1, 2)
    H_c2p, inliers = cv2.findHomography(p_curr, p_prev, cv2.RANSAC, 2.5)
    if H_c2p is None or inliers is None or int(inliers.sum()) < 8:
        return None
    return H_c2p


class PitchCalibrator:
    """Stateful per-frame homography estimator with RANSAC, optical-flow fallback & smoothing.

    Temporal smoothing operates in canonical world space on a 3x3 anchor grid
    projected through `H`, then refits the exact smoothed homography from the
    anchor correspondences. This avoids projective distortion from naive elementwise
    matrix averaging and directly bounds frame-to-frame world jitter.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        *,
        kp_conf_threshold: float = 0.45,
        ransac_reproj_m: float = 1.8,
        max_median_reproj_m: float = 1.8,
        smooth_alpha: float = 0.35,
        max_anchor_jump_m: float = 5.0,
    ) -> None:
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.kp_conf_threshold = float(kp_conf_threshold)
        self.ransac_reproj_m = float(ransac_reproj_m)
        self.max_median_reproj_m = float(max_median_reproj_m)
        self.smooth_alpha = float(smooth_alpha)
        self.max_anchor_jump_m = float(max_anchor_jump_m)

        # 3x3 anchor grid in lower-middle broadcast pitch region for projectively exact smoothing
        xs = np.linspace(0.20, 0.80, 3) * self.frame_width
        ys = np.linspace(0.38, 0.82, 3) * self.frame_height
        gx, gy = np.meshgrid(xs, ys)
        self._anchor_px = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)

        self._smooth_anchor_world: np.ndarray | None = None
        self._last_H: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._consecutive_rejects: int = 0

    def reset(self) -> None:
        self._smooth_anchor_world = None
        self._last_H = None
        self._prev_gray = None
        self._consecutive_rejects = 0

    def _fit_from_keypoints(
        self,
        kp_xy: np.ndarray | None,
        kp_conf: np.ndarray | None,
    ) -> tuple[np.ndarray | None, int, int, float]:
        if kp_xy is None or kp_conf is None or len(kp_xy) != 32:
            return None, 0, 0, float("inf")

        valid = (
            (kp_conf >= self.kp_conf_threshold)
            & (kp_xy[:, 0] > 2.0)
            & (kp_xy[:, 1] > 2.0)
            & (kp_xy[:, 0] < self.frame_width - 2.0)
            & (kp_xy[:, 1] < self.frame_height - 2.0)
        )
        n_kp = int(valid.sum())
        if n_kp < 4:
            return None, n_kp, 0, float("inf")

        src_px = kp_xy[valid].astype(np.float64)
        dst_world = PITCH_KEYPOINTS_CANONICAL[valid]
        if not _check_non_collinear(dst_world) or not _check_non_collinear(src_px):
            return None, n_kp, 0, float("inf")

        H, mask = cv2.findHomography(
            src_px,
            dst_world,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.ransac_reproj_m,
            maxIters=2000,
            confidence=0.995,
        )
        if H is None or mask is None:
            return None, n_kp, 0, float("inf")

        inlier_mask = mask.ravel().astype(bool)
        n_inliers = int(inlier_mask.sum())
        if n_inliers < 4:
            return None, n_kp, n_inliers, float("inf")

        # Refit cleanly using all RANSAC inliers with LMEDS/regular least squares
        if n_inliers >= 4:
            H_refit, _ = cv2.findHomography(src_px[inlier_mask], dst_world[inlier_mask], method=0)
            if H_refit is not None and _is_homography_sane(H_refit, self.frame_width, self.frame_height):
                H = H_refit

        if not _is_homography_sane(H, self.frame_width, self.frame_height):
            return None, n_kp, n_inliers, float("inf")

        pred_world = project_points(H, src_px[inlier_mask])
        errs = np.linalg.norm(pred_world - dst_world[inlier_mask], axis=1)
        med_err = float(np.median(errs))
        if med_err > self.max_median_reproj_m:
            return None, n_kp, n_inliers, med_err

        return H, n_kp, n_inliers, med_err

    def _apply_temporal_smoothing(self, H_cand: np.ndarray, *, allow_snap: bool = False) -> np.ndarray:
        cand_anchors = project_points(H_cand, self._anchor_px)
        if self._smooth_anchor_world is None:
            self._smooth_anchor_world = cand_anchors
            return H_cand

        # Outlier jump rejection (unless we've rejected several frames in a row -> camera cut)
        median_jump = float(np.median(np.linalg.norm(cand_anchors - self._smooth_anchor_world, axis=1)))
        if not allow_snap and median_jump > self.max_anchor_jump_m and self._consecutive_rejects < 4:
            self._consecutive_rejects += 1
            assert self._last_H is not None
            return self._last_H

        self._consecutive_rejects = 0
        if median_jump > self.max_anchor_jump_m * 2.0:
            # Camera cut / hard reset
            self._smooth_anchor_world = cand_anchors
            return H_cand

        a = self.smooth_alpha
        self._smooth_anchor_world = a * cand_anchors + (1.0 - a) * self._smooth_anchor_world
        H_smooth, _ = cv2.findHomography(self._anchor_px, self._smooth_anchor_world, method=0)
        if H_smooth is not None and _is_homography_sane(H_smooth, self.frame_width, self.frame_height):
            return H_smooth
        return H_cand

    def update(
        self,
        kp_xy: np.ndarray | None,
        kp_conf: np.ndarray | None,
        frame_bgr: np.ndarray | None = None,
    ) -> CalibrationResult:
        """Update calibration with the current frame's detected keypoints (and optional image for flow fallback)."""
        curr_gray = (
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            if frame_bgr is not None
            else None
        )

        H_kp, n_kp, n_inliers, med_err = self._fit_from_keypoints(kp_xy, kp_conf)
        source = "failed"
        H_final: np.ndarray | None = None

        if H_kp is not None:
            H_final = self._apply_temporal_smoothing(H_kp)
            source = "keypoints"
        elif self._last_H is not None and self._prev_gray is not None and curr_gray is not None:
            # Optical-flow homography propagation fallback
            H_c2p = _estimate_interframe_homography(self._prev_gray, curr_gray)
            if H_c2p is not None:
                H_prop = self._last_H @ H_c2p
                if _is_homography_sane(H_prop, self.frame_width, self.frame_height):
                    H_final = self._apply_temporal_smoothing(H_prop, allow_snap=True)
                    source = "optical_flow"

        if H_final is None and self._last_H is not None:
            H_final = self._last_H.copy()
            source = "carry_over"

        if H_final is not None:
            self._last_H = H_final

        if curr_gray is not None:
            self._prev_gray = curr_gray

        cam_poly = (
            compute_camera_polygon(H_final, self.frame_width, self.frame_height)
            if H_final is not None
            else None
        )
        return CalibrationResult(
            homography=H_final,
            source=source,
            n_keypoints=n_kp,
            n_inliers=n_inliers,
            reproj_error_m=med_err,
            camera_polygon=cam_poly,
        )
