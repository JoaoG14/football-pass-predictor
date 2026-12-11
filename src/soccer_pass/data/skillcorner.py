"""Ingestion of SkillCorner Open Data into the canonical FrameState & PassEvent schema."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from soccer_pass.schema import (
    AttackingDirection,
    BallState,
    FrameState,
    MatchMetadata,
    PassEvent,
    PitchDimensions,
    PlayerState,
    TeamVisualStyle,
)

FPS = 10.0
DT = 1.0 / FPS
MAX_PLAYER_SPEED_MPS = 12.5
MAX_BALL_SPEED_MPS = 40.0


def _parse_timestamp_seconds(ts: str | None, frame_id: int, fps: float = FPS) -> float:
    """Parse SkillCorner 'HH:MM:SS.ff' timestamp into seconds."""
    if not ts:
        return frame_id / fps
    parts = ts.split(":")
    if len(parts) != 3:
        return frame_id / fps
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return h * 3600.0 + m * 60.0 + s


def _normalize_color(color: str | None, fallback: str) -> str:
    if not color or not isinstance(color, str):
        return fallback
    c = color.strip()
    if not c.startswith("#"):
        c = "#" + c
    return c if len(c) == 7 else fallback


def _ensure_distinct_kit_colors(home_color: str, away_color: str) -> tuple[str, str]:
    """Keep authentic kit colors unless they are visually too close."""
    def hex_to_rgb(h: str) -> tuple[int, int, int]:
        return int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)

    hr, hg, hb = hex_to_rgb(home_color)
    ar, ag, ab = hex_to_rgb(away_color)
    dist = ((hr - ar) ** 2 + (hg - ag) ** 2 + (hb - ab) ** 2) ** 0.5
    if dist < 80:
        return "#2563EB", "#F97316"
    return home_color, away_color


def load_match_metadata(match_dir: Path) -> tuple[MatchMetadata, dict[int, dict]]:
    """Load SkillCorner `{match_id}_match.json` into MatchMetadata and player lookup."""
    match_id = match_dir.name
    meta_path = match_dir / f"{match_id}_match.json"
    raw = json.loads(meta_path.read_text(encoding="utf-8"))

    home_raw = raw["home_team"]
    away_raw = raw["away_team"]
    home_kit = raw.get("home_team_kit") or {}
    away_kit = raw.get("away_team_kit") or {}

    h_col = _normalize_color(home_kit.get("jersey_color"), "#2563EB")
    a_col = _normalize_color(away_kit.get("jersey_color"), "#F43F5E")
    h_col, a_col = _ensure_distinct_kit_colors(h_col, a_col)

    h_num = _normalize_color(home_kit.get("number_color"), "#FFFFFF")
    a_num = _normalize_color(away_kit.get("number_color"), "#0F172A")

    home_style = TeamVisualStyle(
        team_id=str(home_raw["id"]),
        name=home_raw.get("name", home_raw.get("short_name", "Home")),
        acronym=home_raw.get("acronym", "HOM"),
        primary_color=h_col,
        number_color=h_num,
        edge_color="#FFFFFF" if h_col.lower() != "#ffffff" else "#0F172A",
    )
    away_style = TeamVisualStyle(
        team_id=str(away_raw["id"]),
        name=away_raw.get("name", away_raw.get("short_name", "Away")),
        acronym=away_raw.get("acronym", "AWY"),
        primary_color=a_col,
        number_color=a_num,
        edge_color="#FFFFFF" if a_col.lower() != "#ffffff" else "#0F172A",
    )

    home_sides_raw = raw.get("home_team_side") or ["left_to_right", "right_to_left"]
    home_attacking_by_period: dict[int, AttackingDirection] = {}
    for idx, side in enumerate(home_sides_raw, start=1):
        home_attacking_by_period[idx] = (
            "left_to_right" if side == "left_to_right" else "right_to_left"
        )

    score = None
    if raw.get("home_team_score") is not None and raw.get("away_team_score") is not None:
        score = (int(raw["home_team_score"]), int(raw["away_team_score"]))

    metadata = MatchMetadata(
        match_id=match_id,
        home_team=home_style,
        away_team=away_style,
        home_attacking_by_period=home_attacking_by_period,
        fps=FPS,
        pitch_length=float(raw.get("pitch_length") or 105.0),
        pitch_width=float(raw.get("pitch_width") or 68.0),
        date_time=raw.get("date_time"),
        score=score,
    )

    player_lookup: dict[int, dict] = {}
    for p in raw.get("players", []):
        player_lookup[int(p["id"])] = {
            "team_id": str(p["team_id"]),
            "number": p.get("number"),
            "short_name": p.get("short_name"),
            "role": (p.get("player_role") or {}).get("acronym"),
        }

    return metadata, player_lookup


class _CausalVelocityTracker:
    """Strictly causal velocity estimator using trailing linear regression.

    Uses only frames <= current frame (window of up to `window` frames), ensuring
    zero temporal look-ahead leakage and matching real-time broadcast CV behavior.
    """

    def __init__(self, window: int = 5, max_speed: float = MAX_PLAYER_SPEED_MPS, max_gap: int = 3):
        self.window = window
        self.max_speed = max_speed
        self.max_gap = max_gap
        self._hist: dict[int | str, deque[tuple[int, float, float]]] = {}

    def reset(self) -> None:
        self._hist.clear()

    def update(self, entity_id: int | str, frame: int, x: float, y: float) -> tuple[float, float]:
        q = self._hist.get(entity_id)
        if q is None:
            q = deque(maxlen=self.window)
            self._hist[entity_id] = q
        elif q and (frame - q[-1][0] > self.max_gap or frame <= q[-1][0]):
            q.clear()

        q.append((frame, x, y))
        n = len(q)
        if n < 2:
            return 0.0, 0.0

        # OLS slope of x(t) and y(t) over trailing window
        t0 = q[0][0]
        ts = np.fromiter(((item[0] - t0) * DT for item in q), dtype=np.float64, count=n)
        xs = np.fromiter((item[1] for item in q), dtype=np.float64, count=n)
        ys = np.fromiter((item[2] for item in q), dtype=np.float64, count=n)

        t_mean = ts.mean()
        dt_vec = ts - t_mean
        denom = float(np.dot(dt_vec, dt_vec))
        if denom <= 1e-9:
            return 0.0, 0.0

        vx = float(np.dot(dt_vec, xs - xs.mean()) / denom)
        vy = float(np.dot(dt_vec, ys - ys.mean()) / denom)

        speed = (vx * vx + vy * vy) ** 0.5
        if speed > self.max_speed:
            scale = self.max_speed / speed
            vx *= scale
            vy *= scale
        return vx, vy


def iter_canonical_frames(
    match_dir: Path,
    *,
    frame_range: tuple[int, int] | None = None,
    needed_frames: set[int] | None = None,
    velocity_window: int = 5,
) -> Iterator[FrameState]:
    """Stream canonical FrameState objects from a SkillCorner match directory.

    If `frame_range=(start, end)` is provided, tracking starts warming up causal
    velocities `velocity_window` frames before `start` and yields frames in `[start, end]`.
    If `needed_frames` is provided, only frames in `needed_frames` are yielded while
    still maintaining causal velocity state over preceding frames.
    """
    match_dir = Path(match_dir)
    metadata, player_lookup = load_match_metadata(match_dir)
    dims = PitchDimensions(length=metadata.pitch_length, width=metadata.pitch_width)

    warmup_frames: set[int] | None = None
    max_needed_frame: int | None = None
    if needed_frames is not None and needed_frames:
        warmup_frames = set()
        for nf in needed_frames:
            for d in range(velocity_window):
                warmup_frames.add(nf - d)
        max_needed_frame = max(needed_frames)

    start_f = frame_range[0] if frame_range is not None else None
    end_f = frame_range[1] if frame_range is not None else None
    warmup_start = (start_f - velocity_window) if start_f is not None else None

    player_vel = _CausalVelocityTracker(window=velocity_window, max_speed=MAX_PLAYER_SPEED_MPS)
    ball_vel = _CausalVelocityTracker(window=velocity_window, max_speed=MAX_BALL_SPEED_MPS)
    last_period: int | None = None

    tracking_path = match_dir / f"{metadata.match_id}_tracking_extrapolated.jsonl"
    with tracking_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            frame_id = int(rec["frame"])

            if end_f is not None and frame_id > end_f:
                break
            if max_needed_frame is not None and frame_id > max_needed_frame:
                break
            if warmup_start is not None and frame_id < warmup_start:
                continue
            if warmup_frames is not None and frame_id not in warmup_frames:
                continue

            period = rec.get("period")
            if period is None:
                continue
            period = int(period)
            if last_period is not None and period != last_period:
                player_vel.reset()
                ball_vel.reset()
            last_period = period

            raw_players = rec.get("player_data") or []
            if not raw_players:
                continue

            should_yield = True
            if start_f is not None and frame_id < start_f:
                should_yield = False
            if needed_frames is not None and frame_id not in needed_frames:
                should_yield = False

            # Update causal velocities for every player in this frame
            players: list[PlayerState] = []
            for rp in raw_players:
                pid = int(rp["player_id"])
                info = player_lookup.get(pid)
                if info is None:
                    continue
                x, y = dims.scale_xy(float(rp["x"]), float(rp["y"]))
                vx, vy = player_vel.update(pid, frame_id, x, y)
                if should_yield:
                    players.append(
                        PlayerState(
                            id=pid,
                            team=info["team_id"],
                            x=x,
                            y=y,
                            vx=vx,
                            vy=vy,
                            is_detected=bool(rp.get("is_detected", True)),
                            jersey_number=info["number"],
                            name=info["short_name"],
                        )
                    )

            # Update causal ball velocity
            bd = rec.get("ball_data") or {}
            ball: BallState | None = None
            if bd.get("x") is not None and bd.get("y") is not None:
                bx, by = dims.scale_xy(float(bd["x"]), float(bd["y"]))
                bvx, bvy = ball_vel.update("ball", frame_id, bx, by)
                if should_yield:
                    bz = float(bd["z"]) if bd.get("z") is not None else None
                    ball = BallState(x=bx, y=by, z=bz, vx=bvx, vy=bvy)

            if not should_yield:
                continue

            poss = rec.get("possession") or {}
            raw_carrier = poss.get("player_id")
            carrier_id = int(raw_carrier) if raw_carrier is not None else None

            # Determine attacking direction for the possessing team
            if carrier_id is not None and carrier_id in player_lookup:
                poss_team = player_lookup[carrier_id]["team_id"]
                atk_dir = metadata.attacking_direction_for(poss_team, period)
            else:
                group = poss.get("group")
                if group == "away team":
                    atk_dir = metadata.attacking_direction_for(metadata.away_team.team_id, period)
                else:
                    atk_dir = metadata.attacking_direction_for(metadata.home_team.team_id, period)

            # Optional broadcast camera projection polygon
            cam_poly: list[tuple[float, float]] | None = None
            icp = rec.get("image_corners_projection") or {}
            if all(
                icp.get(k) is not None
                for k in (
                    "x_top_left",
                    "y_top_left",
                    "x_top_right",
                    "y_top_right",
                    "x_bottom_right",
                    "y_bottom_right",
                    "x_bottom_left",
                    "y_bottom_left",
                )
            ):
                cam_poly = [
                    dims.scale_xy(float(icp["x_top_left"]), float(icp["y_top_left"])),
                    dims.scale_xy(float(icp["x_top_right"]), float(icp["y_top_right"])),
                    dims.scale_xy(float(icp["x_bottom_right"]), float(icp["y_bottom_right"])),
                    dims.scale_xy(float(icp["x_bottom_left"]), float(icp["y_bottom_left"])),
                ]

            ts = _parse_timestamp_seconds(rec.get("timestamp"), frame_id, fps=metadata.fps)
            yield FrameState(
                frame_id=frame_id,
                timestamp=ts,
                players=players,
                ball=ball,
                carrier_id=carrier_id,
                attacking_direction=atk_dir,
                period=period,
                match_id=metadata.match_id,
                camera_polygon=cam_poly,
            )


def load_pass_events(
    match_dir: Path,
    *,
    pre_pass_lead_frames: int = 3,
    include_unsuccessful: bool = True,
) -> list[PassEvent]:
    """Extract ground-truth pass events from SkillCorner `{match_id}_dynamic_events.csv`.

    Only label metadata (passer, receiver, timing, outcome) is read here; no
    SkillCorner precomputed analytics columns are used as ML features.
    """
    match_dir = Path(match_dir)
    metadata, _ = load_match_metadata(match_dir)
    csv_path = match_dir / f"{metadata.match_id}_dynamic_events.csv"

    usecols = [
        "event_id",
        "event_type",
        "period",
        "frame_start",
        "frame_end",
        "time_end",
        "team_id",
        "attacking_side",
        "player_id",
        "player_targeted_id",
        "end_type",
        "pass_outcome",
    ]
    df = pd.read_csv(csv_path, usecols=usecols, low_memory=False)
    pp = df[df["event_type"] == "player_possession"].reset_index(drop=True)

    # Pre-index next possession start frame for reception timing in visualizations
    next_poss_info: dict[int, tuple[int, int]] = {}
    for i in range(len(pp) - 1):
        cur_p = int(pp.iloc[i]["period"])
        nxt_p = int(pp.iloc[i + 1]["period"])
        if cur_p == nxt_p and pd.notna(pp.iloc[i + 1]["player_id"]):
            next_poss_info[i] = (int(pp.iloc[i + 1]["player_id"]), int(pp.iloc[i + 1]["frame_start"]))

    events: list[PassEvent] = []
    for idx, row in pp.iterrows():
        if row["end_type"] != "pass":
            continue
        if pd.isna(row["player_id"]) or pd.isna(row["player_targeted_id"]):
            continue
        outcome = str(row["pass_outcome"]) if pd.notna(row["pass_outcome"]) else "unknown"
        if not include_unsuccessful and outcome != "successful":
            continue

        passer_id = int(row["player_id"])
        receiver_id = int(row["player_targeted_id"])
        if passer_id == receiver_id:
            continue

        period = int(row["period"])
        pass_frame = int(row["frame_end"])
        decision_frame = max(0, pass_frame - pre_pass_lead_frames)
        team_id = str(int(row["team_id"]))
        atk_dir: AttackingDirection = (
            "left_to_right" if row["attacking_side"] == "left_to_right" else "right_to_left"
        )
        # Parse time_end ('MM:SS.f') into seconds
        ts = pass_frame / metadata.fps
        if isinstance(row["time_end"], str) and ":" in row["time_end"]:
            parts = row["time_end"].split(":")
            if len(parts) == 2:
                ts = float(parts[0]) * 60.0 + float(parts[1])
            elif len(parts) == 3:
                ts = float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])

        rec_frame = None
        nxt = next_poss_info.get(idx)
        if nxt is not None and nxt[0] == receiver_id and nxt[1] >= pass_frame:
            rec_frame = nxt[1]

        events.append(
            PassEvent(
                event_id=str(row["event_id"]),
                match_id=metadata.match_id,
                period=period,
                pass_frame=pass_frame,
                decision_frame=decision_frame,
                timestamp=ts,
                passer_id=passer_id,
                receiver_id=receiver_id,
                team=team_id,
                attacking_direction=atk_dir,
                outcome=outcome,
                possession_start_frame=int(row["frame_start"]),
                reception_frame=rec_frame,
            )
        )

    return events


def load_decision_snapshots(
    match_dir: Path,
    *,
    pre_pass_lead_frames: int = 3,
    include_unsuccessful: bool = True,
) -> list[tuple[PassEvent, FrameState]]:
    """Pair each PassEvent with its pre-pass canonical FrameState snapshot.

    Note: The FrameState's `carrier_id` and `attacking_direction` are explicitly
    aligned to the passing event's passer and attacking direction so the snapshot
    represents the passer's decision context even on one-touch passes.
    """
    events = load_pass_events(
        match_dir,
        pre_pass_lead_frames=pre_pass_lead_frames,
        include_unsuccessful=include_unsuccessful,
    )
    needed = {ev.decision_frame for ev in events}
    frame_map: dict[int, FrameState] = {}
    for frame in iter_canonical_frames(match_dir, needed_frames=needed):
        frame_map[frame.frame_id] = frame

    pairs: list[tuple[PassEvent, FrameState]] = []
    for ev in events:
        frame = frame_map.get(ev.decision_frame)
        if frame is None or frame.period != ev.period:
            continue
        # Ensure both passer and receiver exist in the snapshot
        pids = {p.id for p in frame.players}
        if ev.passer_id not in pids or ev.receiver_id not in pids:
            continue
        # Clone frame with explicit passer as carrier_id & event's attacking_direction
        snapshot = FrameState(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            players=frame.players,
            ball=frame.ball,
            carrier_id=ev.passer_id,
            attacking_direction=ev.attacking_direction,
            period=frame.period,
            match_id=frame.match_id,
            camera_polygon=frame.camera_polygon,
        )
        pairs.append((ev, snapshot))

    return pairs
