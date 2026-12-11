"""Canonical 2D soccer pitch specification and coordinate transforms.

Coordinate Contract (Part A <-> Part B Seam)
--------------------------------------------
- Standard pitch dimensions: 105.0 m (length) x 68.0 m (width).
- Origin (0.0, 0.0): Center spot of the pitch.
- X-axis (length): [-52.5, +52.5] m.
    - x = -52.5 m is the left goal line.
    - x = +52.5 m is the right goal line.
- Y-axis (width): [-34.0, +34.0] m.
    - Right-handed coordinate system: +y points toward the top touchline
      (left wing when attacking left-to-right), -y points toward the bottom
      touchline (right wing when attacking left-to-right).
- Velocities (vx, vy): meters per second (m/s) in the same axes.
- Attacking-direction normalization:
    At feature extraction and model inference time, frames where the possessing
    team attacks right-to-left are rotated 180 degrees around the center spot:
        (x, y, vx, vy) -> (-x, -y, -vx, -vy)
    A 180-degree rotation (rather than horizontal reflection) preserves pitch
    chirality (left/right wing symmetry and angular orientation). After
    normalization, the possessing team ALWAYS attacks left-to-right toward
    (+52.5, 0.0).
"""

from __future__ import annotations

from dataclasses import dataclass

PITCH_LENGTH: float = 105.0
PITCH_WIDTH: float = 68.0
HALF_LENGTH: float = PITCH_LENGTH / 2.0  # 52.5 m
HALF_WIDTH: float = PITCH_WIDTH / 2.0    # 34.0 m

# Standard FIFA / IFAB pitch markings (meters)
GOAL_WIDTH: float = 7.32
HALF_GOAL_WIDTH: float = GOAL_WIDTH / 2.0
PENALTY_AREA_LENGTH: float = 16.5
PENALTY_AREA_WIDTH: float = 40.32
GOAL_AREA_LENGTH: float = 5.5
GOAL_AREA_WIDTH: float = 18.32
PENALTY_SPOT_DIST: float = 11.0
CENTER_CIRCLE_RADIUS: float = 9.15
PENALTY_ARC_RADIUS: float = 9.15

ATTACKING_GOAL_X: float = HALF_LENGTH    # +52.5 m (after L->R normalization)
ATTACKING_GOAL_Y: float = 0.0
DEFENDING_GOAL_X: float = -HALF_LENGTH   # -52.5 m (after L->R normalization)
DEFENDING_GOAL_Y: float = 0.0


@dataclass(frozen=True)
class PitchDimensions:
    """Source pitch dimensions prior to rescaling to canonical 105m x 68m."""

    length: float = PITCH_LENGTH
    width: float = PITCH_WIDTH

    def scale_xy(self, x: float, y: float) -> tuple[float, float]:
        """Linearly rescale raw center-origin (x, y) meters to canonical 105x68m."""
        sx = PITCH_LENGTH / self.length if self.length > 0 else 1.0
        sy = PITCH_WIDTH / self.width if self.width > 0 else 1.0
        return x * sx, y * sy

    def scale_vxy(self, vx: float, vy: float) -> tuple[float, float]:
        """Rescale raw velocities (vx, vy) to canonical 105x68m."""
        sx = PITCH_LENGTH / self.length if self.length > 0 else 1.0
        sy = PITCH_WIDTH / self.width if self.width > 0 else 1.0
        return vx * sx, vy * sy
