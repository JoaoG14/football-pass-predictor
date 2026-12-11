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
    """Single cropped jersey color descriptor for an outfield player detection."""

    track_id: int
    lab_feature: np.ndarray   # (6,) float32: median Lab + IQR/std Lab
    rgb_median: np.ndarray    # (3,) float32: representative RGB color in [0..255]
    weight: float             # Quality weight (fraction of non-grass torso pixels)
    frame_id: int = 0         # Frame index for sliding-window ID-swap resilience


def extract_jersey_sample(
    frame_bgr: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    track_id: int,
    *,
    frame_id: int = 0,
) -> JerseySample | None:
    """Extract a grass-masked upper-torso CIE Lab descriptor from a player bounding box."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8 or bh < 16:
        return None

    # Focus tightly on the jersey torso (excludes head/hair, shorts/socks, and pitch margins)
    tx1 = max(0, int(round(x1 + 0.22 * bw)))
    tx2 = min(w_img, int(round(x1 + 0.78 * bw)))
    ty1 = max(0, int(round(y1 + 0.16 * bh)))
    ty2 = min(h_img, int(round(y1 + 0.50 * bh)))
    if tx2 - tx1 < 4 or ty2 - ty1 < 4:
        return None

    crop_bgr = frame_bgr[ty1:ty2, tx1:tx2]
    crop_hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Grass mask in OpenCV HSV (H in [0..179]): green turf lies roughly in H in [30..92]
    is_grass = (
        (crop_hsv[:, :, 0] >= 28)
        & (crop_hsv[:, :, 0] <= 94)
        & (crop_hsv[:, :, 1] >= 42)
        & (crop_hsv[:, :, 2] >= 35)
    )
    fg_mask = ~is_grass
    n_tot = int(fg_mask.size)
    n_fg = int(fg_mask.sum())
    if n_fg < max(8, int(0.15 * n_tot)):
        # If the team itself wears bright green kits, fall back to central torso crop
        fg_mask = np.ones(crop_bgr.shape[:2], dtype=bool)
        n_fg = n_tot

    crop_lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    fg_lab = crop_lab[fg_mask]
    fg_rgb = crop_rgb[fg_mask]

    med_lab = np.median(fg_lab, axis=0)
    # Include lightness & chroma quartiles to separate striped / two-tone kits cleanly
    q25_lab = np.percentile(fg_lab, 25, axis=0)
    q75_lab = np.percentile(fg_lab, 75, axis=0)
    # Weight median strongly vs spread so clustering is dominated by primary kit color
    feat = np.concatenate([med_lab * 1.5, (q75_lab - q25_lab) * 0.35], axis=0).astype(np.float32)
    med_rgb = np.median(fg_rgb, axis=0).astype(np.float32)

    return JerseySample(
        track_id=track_id,
        lab_feature=feat,
        rgb_median=med_rgb,
        weight=float(n_fg) / max(1.0, float(n_tot)),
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


class ClipTeamClassifier:
    """Locks two consistent team clusters across an entire clip with per-track majority voting.

    Because K-means is fit once on pooled jersey descriptors across the clip and
    each ByteTrack track ID receives a single consensus team label, team identities
    never flip or flicker mid-clip.
    """

    def __init__(self, team_names: tuple[str, str] = ("team_0", "team_1")) -> None:
        self.team_names = team_names
        self._kmeans: KMeans | None = None
        self._cluster_to_team: dict[int, str] = {}
        self._track_team: dict[int, str] = {}
        self._team_rgb: dict[str, np.ndarray] = {}
        self._team_styles: dict[str, TeamVisualStyle] = {}

    @property
    def team_styles(self) -> dict[str, TeamVisualStyle]:
        return dict(self._team_styles)

    def fit(self, samples: list[JerseySample]) -> dict[int, str]:
        """Fit 2-cluster K-means on pooled outfield samples and assign consensus team per track."""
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

        # Store per-track time-indexed votes so sliding-window queries automatically
        # self-correct if ByteTrack ever swaps two opposing players crossing paths.
        self._track_votes: dict[int, list[tuple[int, str, float]]] = defaultdict(list)
        votes: dict[int, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for sample, cid in zip(samples, labels):
            tname = self._cluster_to_team[int(cid)]
            votes[sample.track_id][tname] += sample.weight
            self._track_votes[sample.track_id].append((sample.frame_id, tname, sample.weight))

        self._track_team = {
            tid: max(tvotes.items(), key=lambda kv: kv[1])[0]
            for tid, tvotes in votes.items()
        }
        return dict(self._track_team)

    def predict_track(
        self,
        track_id: int,
        sample: JerseySample | None = None,
        *,
        frame_id: int | None = None,
        window_frames: int = 18,
    ) -> str:
        """Return team for `track_id` using a local temporal vote over locked global centroids."""
        if frame_id is not None and hasattr(self, "_track_votes") and track_id in self._track_votes:
            hist = self._track_votes[track_id]
            local: dict[str, float] = defaultdict(float)
            for fid, tname, w in hist:
                if abs(fid - frame_id) <= window_frames:
                    local[tname] += w
            if local:
                return max(local.items(), key=lambda kv: kv[1])[0]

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
