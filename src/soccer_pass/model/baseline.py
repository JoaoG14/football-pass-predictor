"""Transparent heuristic baselines for next-pass prediction.

Provides:
1. `NearestTeammateBaseline`: pure distance-decay baseline ("nearest teammate").
2. `HeuristicPassBaseline`: interpretable domain heuristic scoring each teammate by
   proximity + passing-lane openness + receiver space + slight forward preference,
   with softmax temperature calibrated on validation matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from soccer_pass.features import FEATURE_INDEX
from soccer_pass.model.evaluate import fit_temperature, group_softmax


@dataclass
class NearestTeammateBaseline:
    """Simplest sanity baseline: score inversely by distance to ball carrier."""

    distance_scale: float = 12.0
    temperature: float = 1.0

    def score_logits(self, X: np.ndarray) -> np.ndarray:
        dist = X[:, FEATURE_INDEX["pass_dist"]]
        return -(dist / self.distance_scale)

    def fit_calibration(self, X_val: np.ndarray, y_val: np.ndarray, val_groups: np.ndarray) -> None:
        logits = self.score_logits(X_val)
        self.temperature = fit_temperature(logits, y_val, val_groups)

    def predict_proba(self, X: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        return group_softmax(self.score_logits(X), group_sizes, temperature=self.temperature)


@dataclass
class HeuristicPassBaseline:
    """Transparent domain-geometry heuristic: 'nearest open teammate with clear lane'.

    Score(j) =
        - w_dist * (pass_dist / 15.0)
        + w_lane * tanh(min_def_dist_to_lane / 5.0)
        + w_angle * (min_def_angle_to_lane / pi)
        + w_space * tanh(recv_nearest_def_dist / 6.0)
        + w_align * angle_to_carrier_vel
        + w_fwd * cos_pass_angle
        - w_offside * is_likely_offside

    Weights are fixed, interpretable domain priors (not learned by gradient boosting);
    only a single scalar temperature is calibrated on validation data so Log-Loss
    and Brier score are fairly compared against trained models.
    """

    w_dist: float = 1.35
    w_lane: float = 1.15
    w_angle: float = 0.85
    w_space: float = 0.65
    w_align: float = 0.55
    w_fwd: float = 0.15
    w_offside: float = 1.25
    temperature: float = 1.0

    def score_logits(self, X: np.ndarray) -> np.ndarray:
        dist = X[:, FEATURE_INDEX["pass_dist"]]
        lane_d = X[:, FEATURE_INDEX["min_def_dist_to_lane"]]
        lane_ang = X[:, FEATURE_INDEX["min_def_angle_to_lane"]]
        space = X[:, FEATURE_INDEX["recv_nearest_def_dist"]]
        align = X[:, FEATURE_INDEX["angle_to_carrier_vel"]]
        fwd = X[:, FEATURE_INDEX["cos_pass_angle"]]
        offside = X[:, FEATURE_INDEX["is_likely_offside"]]

        return (
            -self.w_dist * (dist / 15.0)
            + self.w_lane * np.tanh(lane_d / 5.0)
            + self.w_angle * (lane_ang / np.pi)
            + self.w_space * np.tanh(space / 6.0)
            + self.w_align * align
            + self.w_fwd * fwd
            - self.w_offside * offside
        )

    def fit_calibration(self, X_val: np.ndarray, y_val: np.ndarray, val_groups: np.ndarray) -> None:
        logits = self.score_logits(X_val)
        self.temperature = fit_temperature(logits, y_val, val_groups)

    def predict_proba(self, X: np.ndarray, group_sizes: np.ndarray) -> np.ndarray:
        return group_softmax(self.score_logits(X), group_sizes, temperature=self.temperature)
