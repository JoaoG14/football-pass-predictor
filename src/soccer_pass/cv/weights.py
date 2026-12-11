"""Pretrained soccer CV weight management and sample clip downloader."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parents[3] / "data" / "weights"
DEFAULT_CLIPS_DIR = Path(__file__).resolve().parents[3] / "data" / "broadcast" / "clips"

# HuggingFace open-access pretrained soccer weights
HF_PLAYER_MODEL_REPO = "martinjolif/yolo-football-player-detection"
HF_PLAYER_MODEL_FILE = "yolo-football-player-detection.pt"

HF_PITCH_MODEL_REPO = "martinjolif/yolo-football-pitch-detection"
HF_PITCH_MODEL_FILE = "yolo-football-pitch-detection.pt"

# Optional dedicated high-res ball detector (from roboflow/sports examples)
GDOWN_BALL_MODEL_ID = "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"

# Openly accessible Bundesliga broadcast sample clips (roboflow/sports DFL samples)
SAMPLE_CLIPS: dict[str, str] = {
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
}


@dataclass(frozen=True)
class ModelWeightPaths:
    """Resolved local filesystem paths for Part B pretrained YOLO models."""

    player_detector: Path
    pitch_keypoints: Path
    ball_detector: Path | None = None


def ensure_weights(
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    *,
    include_ball_detector: bool = True,
) -> ModelWeightPaths:
    """Ensure pretrained soccer detection & pitch-keypoint weights exist locally."""
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)

    player_path = weights_dir / "player_detector.pt"
    pitch_path = weights_dir / "pitch_keypoints.pt"
    ball_path = weights_dir / "ball_detector.pt"

    if not player_path.exists() or not pitch_path.exists():
        from huggingface_hub import hf_hub_download

        if not player_path.exists():
            cached = hf_hub_download(repo_id=HF_PLAYER_MODEL_REPO, filename=HF_PLAYER_MODEL_FILE)
            shutil.copy2(cached, player_path)
        if not pitch_path.exists():
            cached = hf_hub_download(repo_id=HF_PITCH_MODEL_REPO, filename=HF_PITCH_MODEL_FILE)
            shutil.copy2(cached, pitch_path)

    resolved_ball: Path | None = None
    if include_ball_detector:
        if not ball_path.exists():
            try:
                import gdown

                gdown.download(
                    f"https://drive.google.com/uc?id={GDOWN_BALL_MODEL_ID}",
                    str(ball_path),
                    quiet=False,
                )
            except Exception:  # noqa: BLE001
                # Gracefully fall back to the ball class built into player_detector.pt
                pass
        if ball_path.exists() and ball_path.stat().st_size > 1_000_000:
            resolved_ball = ball_path

    return ModelWeightPaths(
        player_detector=player_path,
        pitch_keypoints=pitch_path,
        ball_detector=resolved_ball,
    )


def ensure_sample_clip(
    clip_name: str = "2e57b9_0.mp4",
    clips_dir: Path = DEFAULT_CLIPS_DIR,
) -> Path:
    """Download one of the sample broadcast clips if not already present."""
    if clip_name not in SAMPLE_CLIPS:
        raise ValueError(f"Unknown sample clip {clip_name!r}. Choose from {sorted(SAMPLE_CLIPS)}")
    clips_dir = Path(clips_dir)
    clips_dir.mkdir(parents=True, exist_ok=True)
    out_path = clips_dir / clip_name
    if not out_path.exists():
        import gdown

        gdown.download(
            f"https://drive.google.com/uc?id={SAMPLE_CLIPS[clip_name]}",
            str(out_path),
            quiet=False,
        )
    return out_path
