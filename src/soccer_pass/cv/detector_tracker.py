"""Soccer entity detection (YOLO11m + dedicated ball YOLO + YOLOv8-pose keypoints) & ByteTrack."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker

from soccer_pass.cv.weights import ModelWeightPaths


class _TrackerDetBatch:
    """Minimal NumPy detection wrapper matching Ultralytics BYTETracker.update() contract."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, idx) -> _TrackerDetBatch:
        return _TrackerDetBatch(self.xywh[idx], self.conf[idx], self.cls[idx])


@dataclass(slots=True)
class RawEntityDetection:
    """Single tracked or untracked detection in pixel coordinates."""

    track_id: int | None
    role: str  # "player", "goalkeeper", "referee"
    bbox_xyxy: tuple[float, float, float, float]
    conf: float

    @property
    def foot_px(self) -> tuple[float, float]:
        """Bottom-center pixel coordinate of the player bounding box (ground contact point)."""
        x1, _, x2, y2 = self.bbox_xyxy
        return (0.5 * (x1 + x2), y2)


@dataclass(slots=True)
class RawFrameDetections:
    """Per-frame raw CV detections before pitch projection & team classification."""

    frame_id: int
    timestamp: float
    entities: list[RawEntityDetection] = field(default_factory=list)
    ball_candidates_px: list[tuple[float, float, float]] = field(default_factory=list)  # (cx, cy, conf)
    keypoints_xy: np.ndarray | None = None    # (32, 2) float32
    keypoints_conf: np.ndarray | None = None  # (32,) float32


def resolve_device(device: str | None = None) -> str:
    """Select the fastest available accelerator (MPS on Apple Silicon, CUDA, or CPU)."""
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BroadcastDetectorTracker:
    """Runs soccer player/GK/ref/ball detection, 32-keypoint pitch pose, and ByteTrack."""

    def __init__(
        self,
        weights: ModelWeightPaths,
        *,
        fps: float = 25.0,
        device: str = "auto",
        player_imgsz: int = 1280,
        pitch_imgsz: int = 640,
        ball_imgsz: int = 1280,
        player_conf: float = 0.28,
        ball_conf: float = 0.16,
    ) -> None:
        self.device = resolve_device(device)
        self.player_imgsz = int(player_imgsz)
        self.pitch_imgsz = int(pitch_imgsz)
        self.ball_imgsz = int(ball_imgsz)
        self.player_conf = float(player_conf)
        self.ball_conf = float(ball_conf)

        self.player_model = YOLO(str(weights.player_detector))
        self.pitch_model = YOLO(str(weights.pitch_keypoints))
        self.ball_model = YOLO(str(weights.ball_detector)) if weights.ball_detector else None

        # Map model class names cleanly (martinjolif uses {0: ball, 1: goalkeeper, 2: player, 3: referee})
        self._name_map: dict[int, str] = {
            int(k): str(v).lower() for k, v in self.player_model.names.items()
        }

        # Ultralytics BYTETracker for stable player & goalkeeper track IDs
        self._tracker_args = SimpleNamespace(
            track_high_thresh=0.45,
            track_low_thresh=0.15,
            new_track_thresh=0.45,
            track_buffer=int(round(1.6 * fps)),
            match_thresh=0.82,
            fuse_score=True,
        )
        self.tracker = BYTETracker(self._tracker_args)

    def reset_tracker(self) -> None:
        self.tracker = BYTETracker(self._tracker_args)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        frame_id: int,
        timestamp: float,
    ) -> RawFrameDetections:
        """Detect players/GK/referees/ball + pitch keypoints and update ByteTrack IDs."""
        # 1. Player / GK / Referee / Ball detection
        p_res = self.player_model.predict(
            frame_bgr,
            imgsz=self.player_imgsz,
            conf=min(self.player_conf, self.ball_conf),
            iou=0.55,
            device=self.device,
            verbose=False,
        )[0]

        person_boxes: list[list[float]] = []
        person_confs: list[float] = []
        person_cls: list[int] = []  # 0=player, 1=goalkeeper
        referees: list[RawEntityDetection] = []
        ball_cands: list[tuple[float, float, float]] = []

        if p_res.boxes is not None and len(p_res.boxes) > 0:
            xyxy = p_res.boxes.xyxy.cpu().numpy()
            confs = p_res.boxes.conf.cpu().numpy()
            clss = p_res.boxes.cls.cpu().numpy().astype(int)

            for box, cf, cid in zip(xyxy, confs, clss):
                cname = self._name_map.get(int(cid), "player")
                x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                if cname == "ball":
                    if cf >= self.ball_conf:
                        # Bottom-center of ball bbox approximates ground contact point
                        ball_cands.append((0.5 * (x1 + x2), 0.75 * y2 + 0.25 * y1, float(cf)))
                elif cname == "referee":
                    if cf >= self.player_conf:
                        referees.append(
                            RawEntityDetection(
                                track_id=None,
                                role="referee",
                                bbox_xyxy=(x1, y1, x2, y2),
                                conf=float(cf),
                            )
                        )
                elif cname in ("player", "goalkeeper"):
                    if cf >= self.player_conf:
                        person_boxes.append([x1, y1, x2, y2])
                        person_confs.append(float(cf))
                        person_cls.append(1 if cname == "goalkeeper" else 0)

        # 2. Dedicated ball detector booster (runs when available for superior small-ball recall)
        if self.ball_model is not None:
            b_res = self.ball_model.predict(
                frame_bgr,
                imgsz=self.ball_imgsz,
                conf=self.ball_conf,
                iou=0.45,
                device=self.device,
                verbose=False,
            )[0]
            if b_res.boxes is not None and len(b_res.boxes) > 0:
                b_xyxy = b_res.boxes.xyxy.cpu().numpy()
                b_confs = b_res.boxes.conf.cpu().numpy()
                for box, cf in zip(b_xyxy, b_confs):
                    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    # Slight boost (+0.08) for the dedicated ball model's precision
                    ball_cands.append((0.5 * (x1 + x2), 0.75 * y2 + 0.25 * y1, float(cf) + 0.08))

        # 3. ByteTrack update for players & goalkeepers
        entities: list[RawEntityDetection] = []
        if person_boxes:
            xyxy_arr = np.asarray(person_boxes, dtype=np.float32)
            # Convert xyxy -> xywh (center_x, center_y, w, h) expected by BYTETracker
            xywh_arr = np.empty_like(xyxy_arr)
            xywh_arr[:, 0] = 0.5 * (xyxy_arr[:, 0] + xyxy_arr[:, 2])
            xywh_arr[:, 1] = 0.5 * (xyxy_arr[:, 1] + xyxy_arr[:, 3])
            xywh_arr[:, 2] = xyxy_arr[:, 2] - xyxy_arr[:, 0]
            xywh_arr[:, 3] = xyxy_arr[:, 3] - xyxy_arr[:, 1]
            batch = _TrackerDetBatch(
                xywh=xywh_arr,
                conf=np.asarray(person_confs, dtype=np.float32),
                cls=np.asarray(person_cls, dtype=np.float32),
            )
            tracked = self.tracker.update(batch, img=frame_bgr)
            for row in tracked:
                x1, y1, x2, y2, tid, cf, cid = row[:7]
                entities.append(
                    RawEntityDetection(
                        track_id=int(tid),
                        role="goalkeeper" if int(round(cid)) == 1 else "player",
                        bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                        conf=float(cf),
                    )
                )
        entities.extend(referees)

        # 4. Pitch 32-keypoint pose model (native imgsz=640 for peak localization accuracy)
        k_res = self.pitch_model.predict(
            frame_bgr,
            imgsz=self.pitch_imgsz,
            conf=0.30,
            device=self.device,
            verbose=False,
        )[0]
        kp_xy: np.ndarray | None = None
        kp_conf: np.ndarray | None = None
        if k_res.keypoints is not None and len(k_res.keypoints.xy) > 0:
            kp_xy = k_res.keypoints.xy[0].cpu().numpy().astype(np.float32)
            kp_conf = k_res.keypoints.conf[0].cpu().numpy().astype(np.float32)

        return RawFrameDetections(
            frame_id=frame_id,
            timestamp=timestamp,
            entities=entities,
            ball_candidates_px=ball_cands,
            keypoints_xy=kp_xy,
            keypoints_conf=kp_conf,
        )
