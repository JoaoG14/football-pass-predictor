"""End-to-end Broadcast CV -> Canonical FrameState extraction pipeline & JSONL persistence."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from soccer_pass.cv.detector_tracker import BroadcastDetectorTracker, RawFrameDetections
from soccer_pass.cv.kinematics import BallTrackFilter, CausalKinematicsTracker
from soccer_pass.cv.pitch_calibration import CalibrationResult, PitchCalibrator, project_points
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
from soccer_pass.cv.weights import ModelWeightPaths, ensure_weights
from soccer_pass.schema import (
    AttackingDirection,
    BallState,
    FrameState,
    PlayerState,
    TeamVisualStyle,
)


@dataclass(slots=True)
class FrameCVOverlayData:
    """Auxiliary per-frame pixel-space CV metadata for broadcast-side overlays."""

    frame_id: int
    homography: list[list[float]] | None = None
    calibration_source: str = "failed"
    n_keypoints: int = 0
    reproj_error_m: float = 0.0
    # player_id -> (x1, y1, x2, y2) in source video pixels
    player_bboxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    referee_bboxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    ball_px: tuple[float, float] | None = None
    keypoints_px: list[tuple[int, float, float, float]] = field(default_factory=list)  # (idx, x, y, conf)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "homography": self.homography,
            "calibration_source": self.calibration_source,
            "n_keypoints": self.n_keypoints,
            "reproj_error_m": self.reproj_error_m,
            "player_bboxes": {k: list(v) for k, v in self.player_bboxes.items()},
            "referee_bboxes": [list(v) for v in self.referee_bboxes],
            "ball_px": list(self.ball_px) if self.ball_px is not None else None,
            "keypoints_px": [list(kp) for kp in self.keypoints_px],
        }

    @classmethod
    def from_dict(cls, data: dict) -> FrameCVOverlayData:
        return cls(
            frame_id=int(data["frame_id"]),
            homography=data.get("homography"),
            calibration_source=str(data.get("calibration_source", "failed")),
            n_keypoints=int(data.get("n_keypoints", 0)),
            reproj_error_m=float(data.get("reproj_error_m", 0.0)),
            player_bboxes={
                str(k): (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
                for k, v in (data.get("player_bboxes") or {}).items()
            },
            referee_bboxes=[
                (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
                for v in (data.get("referee_bboxes") or [])
            ],
            ball_px=(
                (float(data["ball_px"][0]), float(data["ball_px"][1]))
                if data.get("ball_px") is not None
                else None
            ),
            keypoints_px=[
                (int(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]))
                for kp in (data.get("keypoints_px") or [])
            ],
        )


@dataclass
class BroadcastClipResult:
    """Complete extracted canonical tracking stream and CV metadata for a broadcast clip."""

    video_path: Path
    fps: float
    frame_width: int
    frame_height: int
    start_frame: int
    frames: list[FrameState]
    overlays: list[FrameCVOverlayData]
    team_styles: dict[str, TeamVisualStyle]
    team_attacking_dirs: dict[str, AttackingDirection]
    detected_passes: list[DetectedPassEvent]


def save_broadcast_tracks(result: BroadcastClipResult, out_jsonl: Path) -> Path:
    """Persist canonical FrameStates (plus header & overlay metadata) as JSONL."""
    out_jsonl = Path(out_jsonl)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    header = {
        "record_type": "metadata",
        "video_path": str(result.video_path),
        "fps": result.fps,
        "frame_width": result.frame_width,
        "frame_height": result.frame_height,
        "start_frame": result.start_frame,
        "team_attacking_dirs": result.team_attacking_dirs,
        "team_styles": {
            tid: {
                "team_id": st.team_id,
                "name": st.name,
                "acronym": st.acronym,
                "primary_color": st.primary_color,
                "number_color": st.number_color,
                "edge_color": st.edge_color,
            }
            for tid, st in result.team_styles.items()
        },
        "detected_passes": [
            {
                "pass_frame": ev.pass_frame,
                "reception_frame": ev.reception_frame,
                "passer_id": ev.passer_id,
                "receiver_id": ev.receiver_id,
                "team": ev.team,
                "passer_xy": list(ev.passer_xy),
                "receiver_xy": list(ev.receiver_xy),
                "distance_m": ev.distance_m,
            }
            for ev in result.detected_passes
        ],
    }

    with out_jsonl.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for fs, ov in zip(result.frames, result.overlays):
            rec = {
                "record_type": "frame",
                "frame_state": fs.to_dict(),
                "cv_overlay": ov.to_dict(),
            }
            fh.write(json.dumps(rec) + "\n")
    return out_jsonl


def load_broadcast_tracks(jsonl_path: Path) -> BroadcastClipResult:
    """Load canonical FrameStates & CV overlay metadata from a JSONL track export."""
    jsonl_path = Path(jsonl_path)
    meta: dict = {}
    frames: list[FrameState] = []
    overlays: list[FrameCVOverlayData] = []

    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            rtype = rec.get("record_type")
            if rtype == "metadata":
                meta = rec
            elif rtype == "frame":
                frames.append(FrameState.from_dict(rec["frame_state"]))
                overlays.append(FrameCVOverlayData.from_dict(rec["cv_overlay"]))
            elif "frame_id" in rec and "players" in rec:
                # Plain canonical FrameState.to_dict() JSONL compatibility
                frames.append(FrameState.from_dict(rec))
                overlays.append(FrameCVOverlayData(frame_id=int(rec["frame_id"])))

    team_styles = {
        tid: TeamVisualStyle(**st_d)
        for tid, st_d in (meta.get("team_styles") or {}).items()
    }
    detected_passes = [
        DetectedPassEvent(
            pass_frame=int(ev["pass_frame"]),
            reception_frame=int(ev["reception_frame"]),
            passer_id=ev["passer_id"],
            receiver_id=ev["receiver_id"],
            team=str(ev["team"]),
            passer_xy=(float(ev["passer_xy"][0]), float(ev["passer_xy"][1])),
            receiver_xy=(float(ev["receiver_xy"][0]), float(ev["receiver_xy"][1])),
            distance_m=float(ev["distance_m"]),
        )
        for ev in (meta.get("detected_passes") or [])
    ]
    return BroadcastClipResult(
        video_path=Path(meta.get("video_path", "")),
        fps=float(meta.get("fps", 25.0)),
        frame_width=int(meta.get("frame_width", 1920)),
        frame_height=int(meta.get("frame_height", 1080)),
        start_frame=int(meta.get("start_frame", 0)),
        frames=frames,
        overlays=overlays,
        team_styles=team_styles,
        team_attacking_dirs=dict(meta.get("team_attacking_dirs") or {}),
        detected_passes=detected_passes,
    )


def extract_broadcast_tracks(
    video_path: Path,
    *,
    weights: ModelWeightPaths | None = None,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    device: str = "auto",
    team0_attack_dir: AttackingDirection | None = None,
    team_names_display: tuple[tuple[str, str], tuple[str, str]] | None = None,
    show_progress: bool = True,
) -> BroadcastClipResult:
    """Run full Part B broadcast CV extraction on a local MP4 clip.

    Two-pass design (fast and clean):
      Pass 1: Detection, ByteTrack, 32-keypoint RANSAC/optical-flow homography,
              and jersey crop collection across the requested clip window.
      Pass 2: Global clip-locked 2-team clustering (zero mid-clip team flips),
              off-pitch filtering, short-gap ball tracking, strictly causal
              kinematics, possession debouncing, and canonical FrameState assembly.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Broadcast video not found: {video_path}")

    resolved_weights = weights or ensure_weights(include_ball_detector=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = max(0, int(round(start_sec * fps)))
    if duration_sec is not None:
        end_frame = min(total_frames, start_frame + int(round(duration_sec * fps)))
    else:
        end_frame = total_frames
    n_frames = max(0, end_frame - start_frame)
    if n_frames == 0:
        cap.release()
        raise ValueError(f"Empty frame window [{start_frame}, {end_frame}) for {video_path}")

    detector = BroadcastDetectorTracker(resolved_weights, fps=fps, device=device)
    calibrator = PitchCalibrator(width, height)

    raw_dets: list[RawFrameDetections] = []
    calibs: list[CalibrationResult] = []
    jersey_samples: list[JerseySample] = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    pbar = tqdm(range(n_frames), desc=f"CV Track {video_path.name}", disable=not show_progress)
    for offset in pbar:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        fid = start_frame + offset
        ts = fid / fps

        rdet = detector.process_frame(frame_bgr, frame_id=fid, timestamp=ts)
        cal = calibrator.update(rdet.keypoints_xy, rdet.keypoints_conf, frame_bgr=frame_bgr)

        raw_dets.append(rdet)
        calibs.append(cal)

        # Collect on-pitch outfield jersey crops for global clip-locked team clustering
        if cal.homography is not None:
            for ent in rdet.entities:
                if ent.role != "player" or ent.track_id is None:
                    continue
                wx, wy = project_points(cal.homography, np.array(ent.foot_px, dtype=np.float64))
                if -54.0 <= wx <= 54.0 and -35.0 <= wy <= 35.0:
                    sample = extract_jersey_sample(frame_bgr, ent.bbox_xyxy, ent.track_id, frame_id=fid)
                    if sample is not None:
                        jersey_samples.append(sample)
    cap.release()

    # Backfill leading frames if calibration succeeded after a few initial frames
    first_valid_cal = next((c for c in calibs if c.homography is not None), None)
    if first_valid_cal is not None:
        for i in range(len(calibs)):
            if calibs[i].homography is None:
                calibs[i] = first_valid_cal
            else:
                break

    # Filter out ultra-short spurious touchline/assistant-referee track blips (<6 frames on full clips)
    # and lock goalkeeper track IDs across the clip so frame-level YOLO player/GK role flicker
    # never flips a goalkeeper's team assignment or pollutes outfield jersey clustering.
    track_onpitch_counts: dict[int, int] = defaultdict(int)
    track_gk_counts: dict[int, int] = defaultdict(int)
    track_xs: dict[int, list[float]] = defaultdict(list)
    for rdet, cal in zip(raw_dets, calibs):
        if cal.homography is None:
            continue
        for ent in rdet.entities:
            if ent.role == "referee" or ent.track_id is None:
                continue
            wx, wy = project_points(cal.homography, np.array(ent.foot_px, dtype=np.float64))
            if -54.2 <= wx <= 54.2 and -35.2 <= wy <= 35.2:
                track_onpitch_counts[ent.track_id] += 1
                track_xs[ent.track_id].append(float(wx))
                if ent.role == "goalkeeper":
                    track_gk_counts[ent.track_id] += 1

    min_track_frames = min(6, max(1, len(raw_dets) // 4))
    valid_track_ids = {tid for tid, cnt in track_onpitch_counts.items() if cnt >= min_track_frames}
    gk_track_median_x: dict[int, float] = {}
    for tid in valid_track_ids:
        n_tot = track_onpitch_counts[tid]
        n_gk = track_gk_counts.get(tid, 0)
        med_x = float(np.median(track_xs[tid]))
        if (n_gk / max(1, n_tot)) >= 0.20 or (n_gk >= 3 and abs(med_x) >= 30.0):
            gk_track_median_x[tid] = med_x
    gk_track_ids = set(gk_track_median_x.keys())

    # Global clip-level 2-team clustering over outfield tracks only (zero mid-clip team flips)
    jersey_samples = [
        s for s in jersey_samples if s.track_id in valid_track_ids and s.track_id not in gk_track_ids
    ]
    team_clf = ClipTeamClassifier(team_names=("team_0", "team_1"))
    team_clf.fit(jersey_samples)
    team_styles = team_clf.team_styles
    if team_names_display is not None:
        (n0, a0), (n1, a1) = team_names_display
        if "team_0" in team_styles:
            team_styles["team_0"].name = n0
            team_styles["team_0"].acronym = a0
        if "team_1" in team_styles:
            team_styles["team_1"].name = n1
            team_styles["team_1"].acronym = a1

    # Estimate attacking directions from clip-wide outfield positioning (or CLI override)
    outfield_x_by_team: dict[str, list[float]] = defaultdict(list)
    for rdet, cal in zip(raw_dets, calibs):
        if cal.homography is None:
            continue
        for ent in rdet.entities:
            if (
                ent.role == "player"
                and ent.track_id is not None
                and ent.track_id in valid_track_ids
                and ent.track_id not in gk_track_ids
            ):
                wx, wy = project_points(cal.homography, np.array(ent.foot_px, dtype=np.float64))
                if -54.0 <= wx <= 54.0 and -35.0 <= wy <= 35.0:
                    tname = team_clf.predict_track(ent.track_id)
                    outfield_x_by_team[tname].append(float(wx))

    team_attack_dirs = infer_attacking_directions(
        ("team_0", "team_1"),
        outfield_x_by_team=outfield_x_by_team,
        override_team0_dir=team0_attack_dir,
    )

    # Project all ball candidates to canonical world coordinates and run robust ball tracker
    ball_world_cands: list[list[tuple[float, float, float]]] = []
    for rdet, cal in zip(raw_dets, calibs):
        if cal.homography is None or not rdet.ball_candidates_px:
            ball_world_cands.append([])
            continue
        pts_px = np.array([[bx, by] for bx, by, _ in rdet.ball_candidates_px], dtype=np.float64)
        pts_w = project_points(cal.homography, pts_px)
        ball_world_cands.append(
            [
                (float(pts_w[i, 0]), float(pts_w[i, 1]), float(rdet.ball_candidates_px[i][2]))
                for i in range(len(pts_w))
            ]
        )

    ball_filter = BallTrackFilter(fps=fps)
    filtered_ball = ball_filter.filter_and_interpolate(ball_world_cands)

    # Pass 2: Assemble canonical FrameStates with causal kinematics & debounced possession
    player_kin = CausalKinematicsTracker(fps=fps, window_sec=0.40, pos_ema_alpha=0.55)
    possession = PossessionTracker(fps=fps)

    frames: list[FrameState] = []
    overlays: list[FrameCVOverlayData] = []
    detected_passes: list[DetectedPassEvent] = []

    for rdet, cal, bstate in zip(raw_dets, calibs, filtered_ball):
        H = cal.homography
        players: list[PlayerState] = []
        player_bboxes: dict[str, tuple[float, float, float, float]] = {}
        referee_bboxes: list[tuple[float, float, float, float]] = []

        if H is not None:
            seen_ids: set[int] = set()
            for ent in rdet.entities:
                if ent.role == "referee":
                    referee_bboxes.append(ent.bbox_xyxy)
                    continue
                if ent.track_id is None or ent.track_id in seen_ids or ent.track_id not in valid_track_ids:
                    continue

                wx_raw, wy_raw = project_points(H, np.array(ent.foot_px, dtype=np.float64))
                # Drop coaches / subs / ball-boys outside the touchlines & goal lines
                if not (-54.2 <= wx_raw <= 54.2 and -35.2 <= wy_raw <= 35.2):
                    continue

                seen_ids.add(ent.track_id)
                if ent.track_id in gk_track_ids:
                    team = assign_goalkeeper_team(gk_track_median_x[ent.track_id], team_attack_dirs)
                else:
                    team = team_clf.predict_track(ent.track_id, frame_id=rdet.frame_id)

                sx, sy, vx, vy = player_kin.update(ent.track_id, rdet.frame_id, float(wx_raw), float(wy_raw))
                # Clamp slightly to canonical pitch bounds for clean downstream geometry
                sx = float(np.clip(sx, -52.5, 52.5))
                sy = float(np.clip(sy, -34.0, 34.0))

                players.append(
                    PlayerState(
                        id=ent.track_id,
                        team=team,
                        x=sx,
                        y=sy,
                        vx=vx,
                        vy=vy,
                        is_detected=True,
                    )
                )
                player_bboxes[str(ent.track_id)] = ent.bbox_xyxy

        ball_obj: BallState | None = None
        ball_px: tuple[float, float] | None = None
        if bstate is not None:
            bx, by, bvx, bvy, _is_obs = bstate
            ball_obj = BallState(
                x=float(np.clip(bx, -52.5, 52.5)),
                y=float(np.clip(by, -34.0, 34.0)),
                vx=bvx,
                vy=bvy,
            )
            if H is not None:
                try:
                    H_inv = np.linalg.inv(H)
                    bpx = project_points(H_inv, np.array([ball_obj.x, ball_obj.y], dtype=np.float64))
                    if np.all(np.isfinite(bpx)):
                        ball_px = (float(bpx[0]), float(bpx[1]))
                except np.linalg.LinAlgError:
                    ball_px = None

        carrier_id, pass_ev = possession.update(rdet.frame_id, players, ball_obj)
        if pass_ev is not None:
            detected_passes.append(pass_ev)

        # Attacking direction belongs to the possessing team (default to team_0 if free ball)
        carrier = next((p for p in players if p.id == carrier_id), None)
        if carrier is not None:
            atk_dir = team_attack_dirs.get(carrier.team, "left_to_right")
        else:
            atk_dir = team_attack_dirs.get("team_0", "left_to_right")

        frames.append(
            FrameState(
                frame_id=rdet.frame_id,
                timestamp=rdet.timestamp,
                players=players,
                ball=ball_obj,
                carrier_id=carrier_id,
                attacking_direction=atk_dir,
                match_id=video_path.stem,
                camera_polygon=cal.camera_polygon,
            )
        )

        kps_list: list[tuple[int, float, float, float]] = []
        if rdet.keypoints_xy is not None and rdet.keypoints_conf is not None:
            for k_idx in range(len(rdet.keypoints_xy)):
                kc = float(rdet.keypoints_conf[k_idx])
                kx, ky = float(rdet.keypoints_xy[k_idx, 0]), float(rdet.keypoints_xy[k_idx, 1])
                if kc >= 0.45 and (kx > 2.0 or ky > 2.0):
                    kps_list.append((k_idx, kx, ky, kc))

        overlays.append(
            FrameCVOverlayData(
                frame_id=rdet.frame_id,
                homography=H.tolist() if H is not None else None,
                calibration_source=cal.source,
                n_keypoints=cal.n_keypoints,
                reproj_error_m=0.0 if not np.isfinite(cal.reproj_error_m) else float(cal.reproj_error_m),
                player_bboxes=player_bboxes,
                referee_bboxes=referee_bboxes,
                ball_px=ball_px,
                keypoints_px=kps_list,
            )
        )

    return BroadcastClipResult(
        video_path=video_path,
        fps=fps,
        frame_width=width,
        frame_height=height,
        start_frame=start_frame,
        frames=frames,
        overlays=overlays,
        team_styles=team_styles,
        team_attacking_dirs=team_attack_dirs,
        detected_passes=detected_passes,
    )
