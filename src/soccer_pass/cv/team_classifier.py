"""Consistent team classification from grass-masked jersey crops in CIE Lab space."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans

from soccer_pass.schema import TeamVisualStyle


@dataclass(slots=True)
class JerseySample:
    """Single cropped kit color descriptor for an outfield player detection."""

    track_id: int
    lab_feature: np.ndarray   # (15,) float32: torso (q25, med, q75) + shorts (q25, med) Lab
    rgb_median: np.ndarray    # (3,) float32: representative torso RGB color in [0..255]
    weight: float             # Quality weight (fraction of non-grass kit pixels)
    frame_id: int = 0         # Frame index for changepoint ID-swap resilience


def _extract_region_pixels(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    xr0: float,
    xr1: float,
    yr0: float,
    yr1: float,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Extract grass-masked CIE Lab & RGB foreground pixels from a normalized bbox sub-region."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    tx1 = max(0, int(round(x1 + xr0 * bw)))
    tx2 = min(w_img, int(round(x1 + xr1 * bw)))
    ty1 = max(0, int(round(y1 + yr0 * bh)))
    ty2 = min(h_img, int(round(y1 + yr1 * bh)))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None

    crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Pitch turf mask in OpenCV HSV (H in [0..179]):
    # Keep H strictly in turf-green [28..72] and require V >= 78 so dark navy/charcoal
    # jerseys or shadowed shorts are NEVER falsely masked out as grass.
    is_grass = (
        (crop_hsv[:, :, 0] >= 28)
        & (crop_hsv[:, :, 0] <= 72)
        & (crop_hsv[:, :, 1] >= 50)
        & (crop_hsv[:, :, 2] >= 78)
    )
    fg_mask = ~is_grass
    n_tot = int(fg_mask.size)
    n_fg = int(fg_mask.sum())
    if n_fg < max(6, int(0.12 * n_tot)):
        # If the team itself wears bright green kits, fall back to full sub-crop
        fg_mask = np.ones(crop_bgr.shape[:2], dtype=bool)
        n_fg = n_tot

    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    return crop_lab[fg_mask], crop_rgb[fg_mask], float(n_fg) / max(1.0, float(n_tot))


def extract_jersey_sample(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    track_id: int,
    *,
    frame_id: int = 0,
) -> JerseySample | None:
    """Extract a back-number-resistant jersey + shorts CIE Lab descriptor from a player bbox.

    Combines upper-torso quartiles (q25, median, q75) with lower-kit/shorts statistics
    (q25, median) after turf-only HSV masking. Retaining lower-quartile torso pixels and
    shorts color ensures dark jerseys with large bright white back numbers stay cleanly
    separated from white kits across both front and rear views.
    """
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8 or bh < 16:
        return None

    torso = _extract_region_pixels(frame_bgr, bbox_xyxy, 0.20, 0.80, 0.16, 0.52)
    if torso is None:
        return None
    t_lab, t_rgb, t_weight = torso

    t_q25 = np.percentile(t_lab, 25, axis=0)
    t_med = np.median(t_lab, axis=0)
    t_q75 = np.percentile(t_lab, 75, axis=0)

    shorts = _extract_region_pixels(frame_bgr, bbox_xyxy, 0.22, 0.78, 0.52, 0.74)
    if shorts is not None and shorts[2] >= 0.20:
        s_lab, _, s_weight = shorts
        s_q25 = np.percentile(s_lab, 25, axis=0)
        s_med = np.median(s_lab, axis=0)
        weight = 0.65 * t_weight + 0.35 * s_weight
    else:
        s_q25 = t_q25
        s_med = t_med
        weight = t_weight

    # Weighted Lab descriptor: torso primary + shorts anchor (resists large back numbers
    # AND separates contrasting shirt/shorts combinations cleanly)
    feat = np.concatenate(
        [t_q25 * 1.0, t_med * 1.2, t_q75 * 0.5, s_q25 * 0.75, s_med * 0.75],
        axis=0,
    ).astype(np.float32)

    # Use lower-half-trimmed representative RGB so white back numbers don't bleach dark styles
    med_rgb = np.median(t_rgb, axis=0).astype(np.float32)

    return JerseySample(
        track_id=track_id,
        lab_feature=feat,
        rgb_median=med_rgb,
        weight=float(weight),
        frame_id=frame_id,
    )


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = (int(np.clip(round(float(v)), 0, 255)) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _relative_luminance(rgb: np.ndarray) -> float:
    r, g, b = float(rgb[0]) / 255.0, float(rgb[1]) / 255.0, float(rgb[2]) / 255.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _stylize_kit_rgb(rgb: np.ndarray) -> tuple[str, str, str]:
    """Convert raw median kit RGB to crisp (primary_hex, number_hex, edge_hex) for overlays.

    Broadcast stadium lighting often desaturates dark navy/black kits into muddy
    blue-gray. We preserve true kit hue while boosting contrast & saturation so
    both teams pop unmistakably on the dark tactical radar and green broadcast turf.
    """
    lum = _relative_luminance(rgb)
    if lum > 0.72:
        # Clean crisp white/light kit
        return "#F8FAFC", "#0F172A", "#1E293B"

    # Convert to OpenCV HSV to check saturation & hue
    bgr_px = np.uint8([[[int(np.clip(rgb[2], 0, 255)), int(np.clip(rgb[1], 0, 255)), int(np.clip(rgb[0], 0, 255))]]])
    hsv = cv2.cvtColor(bgr_px, cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    h, s, v = float(hsv[0]), float(hsv[1]), float(hsv[2])

    # Off-white / light kits with chest sponsors or stripes (high luminance, low saturation)
    if lum > 0.64 and s < 55.0:
        return "#F8FAFC", "#0F172A", "#1E293B"

    # Muted dark/navy kits under stadium floodlights (low saturation, low-mid value)
    if s < 65.0 and lum < 0.50:
        # Check dominant channel: red-leaning -> crimson, otherwise rich cobalt blue
        if float(rgb[0]) > float(rgb[2]) + 18.0:
            return "#E11D48", "#FFFFFF", "#FFFFFF"
        return "#2563EB", "#FFFFFF", "#FFFFFF"

    # Boost saturation & brightness moderately so colored kits stay vivid on dark radar
    hsv_boost = np.uint8([[[int(round(h)), int(min(240, max(150, s * 1.45))), int(min(245, max(165, v * 1.25)))]]])
    rgb_boost = cv2.cvtColor(hsv_boost, cv2.COLOR_HSV2RGB)[0, 0]
    num_col = "#0F172A" if _relative_luminance(rgb_boost) > 0.68 else "#FFFFFF"
    return _rgb_to_hex(rgb_boost), num_col, "#FFFFFF"


def _detect_sustained_track_swap(
    hist: list[tuple[int, str, float]],
    team_names: tuple[str, str],
    *,
    min_segment_samples: int = 10,
    min_segment_purity: float = 0.85,
    min_gain_fraction: float = 0.12,
) -> tuple[int, str, str] | None:
    """Detect a single sustained ByteTrack ID swap via exact 1-changepoint segmentation.

    Returns `(split_frame_id, left_team, right_team)` ONLY when a step change divides
    the track into two sustained, high-purity opposite-team regimes that meaningfully
    improve over a single constant team label. Transient mid-clip appearance glitches
    (e.g., a player turning away to show a large back number) form a temporary island
    and are guaranteed NOT to trigger a swap.
    """
    n = len(hist)
    if n < 2 * min_segment_samples:
        return None

    t0, t1 = team_names
    hist_sorted = sorted(hist, key=lambda item: item[0])

    # Prefix sums of weighted votes for team_0 and team_1
    pref0 = np.zeros(n + 1, dtype=np.float64)
    pref1 = np.zeros(n + 1, dtype=np.float64)
    for idx, (_fid, tname, w) in enumerate(hist_sorted):
        pref0[idx + 1] = pref0[idx] + (w if tname == t0 else 0.0)
        pref1[idx + 1] = pref1[idx] + (w if tname == t1 else 0.0)

    total_w = float(pref0[n] + pref1[n])
    if total_w <= 1e-9:
        return None
    const_agree = max(float(pref0[n]), float(pref1[n]))

    best_score = const_agree + min_gain_fraction * total_w
    best_split: tuple[int, str, str] | None = None

    for k in range(min_segment_samples, n - min_segment_samples + 1):
        # Do not split between duplicate observations on the exact same frame
        if hist_sorted[k][0] <= hist_sorted[k - 1][0]:
            continue
        wL0 = float(pref0[k])
        wL1 = float(pref1[k])
        wR0 = float(pref0[n] - pref0[k])
        wR1 = float(pref1[n] - pref1[k])
        wL = wL0 + wL1
        wR = wR0 + wR1
        if wL <= 1e-9 or wR <= 1e-9:
            continue

        # Candidate A: left = t0, right = t1
        if (wL0 / wL) >= min_segment_purity and (wR1 / wR) >= min_segment_purity:
            score = wL0 + wR1
            if score > best_score:
                best_score = score
                best_split = (hist_sorted[k][0], t0, t1)

        # Candidate B: left = t1, right = t0
        if (wL1 / wL) >= min_segment_purity and (wR0 / wR) >= min_segment_purity:
            score = wL1 + wR0
            if score > best_score:
                best_score = score
                best_split = (hist_sorted[k][0], t1, t0)

    return best_split


class ClipTeamClassifier:
    """Locks two consistent team clusters across an entire clip with global track consensus.

    K-means is fit once on pooled jersey+shorts Lab descriptors across the clip, weighted
    by cluster-distance margin. Each ByteTrack track ID receives a single global consensus
    team label (zero transient mid-clip flickers), only allowing a changepoint switch when
    there is strong, sustained evidence of an actual opposing-team ByteTrack ID swap.
    """

    def __init__(self, team_names: tuple[str, str] = ("team_0", "team_1")) -> None:
        self.team_names = team_names
        self._kmeans: KMeans | None = None
        self._cluster_to_team: dict[int, str] = {}
        self._track_team: dict[int, str] = {}
        self._track_swap: dict[int, tuple[int, str, str]] = {}
        self._team_rgb: dict[str, np.ndarray] = {}
        self._team_styles: dict[str, TeamVisualStyle] = {}

    @property
    def team_styles(self) -> dict[str, TeamVisualStyle]:
        return dict(self._team_styles)

    def fit(self, samples: list[JerseySample]) -> dict[int, str]:
        """Fit 2-cluster K-means on pooled outfield samples and assign consensus team per track."""
        self._track_swap = {}
        if not samples:
            self._team_styles = {
                self.team_names[0]: TeamVisualStyle(self.team_names[0], "Team A", "TMA", "#2563EB", "#FFFFFF", "#FFFFFF"),
                self.team_names[1]: TeamVisualStyle(self.team_names[1], "Team B", "TMB", "#F43F5E", "#FFFFFF", "#FFFFFF"),
            }
            return {}

        X = np.stack([s.lab_feature for s in samples], axis=0)
        weights = np.array([s.weight for s in samples], dtype=np.float64)

        if len(samples) < 2:
            self._track_team = {s.track_id: self.team_names[0] for s in samples}
            return dict(self._track_team)

        km = KMeans(n_clusters=2, n_init=16, random_state=42)
        labels = km.fit_predict(X, sample_weight=weights)
        self._kmeans = km

        # Order clusters deterministically: brighter kit -> team_0, darker kit -> team_1
        rgb_by_cluster: dict[int, np.ndarray] = {}
        for cid in (0, 1):
            mask = labels == cid
            if np.any(mask):
                rgbs = np.stack([samples[i].rgb_median for i in np.where(mask)[0]], axis=0)
                rgb_by_cluster[cid] = np.median(rgbs, axis=0)
            else:
                rgb_by_cluster[cid] = np.array([128.0, 128.0, 128.0], dtype=np.float32)

        ordered_cids = sorted((0, 1), key=lambda c: _relative_luminance(rgb_by_cluster[c]), reverse=True)
        self._cluster_to_team = {
            ordered_cids[0]: self.team_names[0],
            ordered_cids[1]: self.team_names[1],
        }

        # Build authentic kit visual styles
        acronyms = ("TMA", "TMB")
        names = ("Light Kit", "Dark Kit")
        for idx, cid in enumerate(ordered_cids):
            tname = self.team_names[idx]
            rgb = rgb_by_cluster[cid]
            self._team_rgb[tname] = rgb
            prim, num_c, edge_c = _stylize_kit_rgb(rgb)
            self._team_styles[tname] = TeamVisualStyle(
                team_id=tname,
                name=names[idx],
                acronym=acronyms[idx],
                primary_color=prim,
                number_color=num_c,
                edge_color=edge_c,
            )

        # Ensure the two team colors are clearly distinguishable visually
        rgb0 = self._team_rgb[self.team_names[0]]
        rgb1 = self._team_rgb[self.team_names[1]]
        if float(np.linalg.norm(rgb0 - rgb1)) < 55.0:
            self._team_styles[self.team_names[0]].primary_color = "#38BDF8"
            self._team_styles[self.team_names[0]].number_color = "#0F172A"
            self._team_styles[self.team_names[1]].primary_color = "#F43F5E"
            self._team_styles[self.team_names[1]].number_color = "#FFFFFF"

        # Compute distance-margin confidence per sample so ambiguous/occluded crops carry
        # much lower vote weight than crisp kit observations.
        centers = km.cluster_centers_
        d0 = np.linalg.norm(X - centers[0], axis=1)
        d1 = np.linalg.norm(X - centers[1], axis=1)
        center_sep = max(float(np.linalg.norm(centers[0] - centers[1])), 1e-6)
        margins = np.clip(np.abs(d0 - d1) / center_sep, 0.05, 1.0)

        self._track_votes: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
        votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for sample, cid, margin in zip(samples, labels, margins):
            tname = self._cluster_to_team[int(cid)]
            eff_w = float(sample.weight) * float(margin)
            votes[sample.track_id][tname] += eff_w
            self._track_votes[sample.track_id].append((sample.frame_id, tname, eff_w))

        self._track_team = {
            tid: max(tvotes.items(), key=lambda kv: kv[1])[0]
            for tid, tvotes in votes.items()
        }

        # Prefer global track consensus; only accept a changepoint if there is strong,
        # sustained evidence of a real opposing-team ByteTrack ID swap.
        for tid, hist in self._track_votes.items():
            swap = _detect_sustained_track_swap(hist, self.team_names)
            if swap is not None:
                self._track_swap[tid] = swap

        return dict(self._track_team)

    def predict_track(
        self,
        track_id: int,
        sample: JerseySample | None = None,
        *,
        frame_id: int | None = None,
        window_frames: int = 18,
    ) -> str:
        """Return rock-solid team for `track_id` (global consensus + verified swap changepoint)."""
        _ = window_frames  # Kept in signature for backwards compatibility
        if frame_id is not None and track_id in self._track_swap:
            split_fid, left_team, right_team = self._track_swap[track_id]
            return left_team if frame_id < split_fid else right_team

        if track_id in self._track_team:
            return self._track_team[track_id]
        if sample is not None and self._kmeans is not None:
            cid = int(self._kmeans.predict(sample.lab_feature[None, :])[0])
            return self._cluster_to_team[cid]
        return self.team_names[0]


def assign_goalkeeper_team(
    gk_x: float,
    team_attacking_dirs: dict[str, str],
) -> str:
    """Assign a goalkeeper to the team defending the nearer goal (x < 0 -> left goal)."""
    # A team attacking left_to_right defends the LEFT goal (x = -52.5)
    for team_id, direction in team_attacking_dirs.items():
        if gk_x < 0.0 and direction == "left_to_right":
            return team_id
        if gk_x >= 0.0 and direction == "right_to_left":
            return team_id
    return next(iter(team_attacking_dirs.keys()))
