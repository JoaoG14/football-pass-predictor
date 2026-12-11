"""Part B: Broadcast Computer Vision pipeline -> Canonical FrameState & Split-Screen Demo."""

from soccer_pass.cv.compositor import (
    SplitScreenConfig,
    render_broadcast_overlay,
    render_split_screen_demo,
)
from soccer_pass.cv.kinematics import BallTrackFilter, CausalKinematicsTracker
from soccer_pass.cv.pipeline import (
    BroadcastClipResult,
    FrameCVOverlayData,
    extract_broadcast_tracks,
    load_broadcast_tracks,
    save_broadcast_tracks,
)
from soccer_pass.cv.pitch_calibration import (
    PITCH_KEYPOINTS_CANONICAL,
    CalibrationResult,
    PitchCalibrator,
    compute_camera_polygon,
    project_points,
    world_to_image,
)
from soccer_pass.cv.possession import (
    DetectedPassEvent,
    PossessionTracker,
    infer_attacking_directions,
)
from soccer_pass.cv.team_classifier import (
    ClipTeamClassifier,
    JerseySample,
    assign_goalkeeper_team,
    extract_jersey_sample,
)
from soccer_pass.cv.weights import (
    DEFAULT_CLIPS_DIR,
    DEFAULT_WEIGHTS_DIR,
    ModelWeightPaths,
    ensure_sample_clip,
    ensure_weights,
)

__all__ = [
    "BallTrackFilter",
    "BroadcastClipResult",
    "CalibrationResult",
    "CausalKinematicsTracker",
    "ClipTeamClassifier",
    "DEFAULT_CLIPS_DIR",
    "DEFAULT_WEIGHTS_DIR",
    "DetectedPassEvent",
    "FrameCVOverlayData",
    "JerseySample",
    "ModelWeightPaths",
    "PITCH_KEYPOINTS_CANONICAL",
    "PitchCalibrator",
    "PossessionTracker",
    "SplitScreenConfig",
    "assign_goalkeeper_team",
    "compute_camera_polygon",
    "ensure_sample_clip",
    "ensure_weights",
    "extract_broadcast_tracks",
    "extract_jersey_sample",
    "infer_attacking_directions",
    "load_broadcast_tracks",
    "project_points",
    "render_broadcast_overlay",
    "render_split_screen_demo",
    "save_broadcast_tracks",
    "world_to_image",
]
