"""Canonical data structures shared between Part A (ML/Viz) and Part B (Broadcast CV)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

PlayerId = int | str
AttackingDirection = Literal["left_to_right", "right_to_left"]


@dataclass(slots=True)
class PlayerState:
    """Canonical per-player kinematics on the 105m x 68m pitch."""

    id: PlayerId
    team: str
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    # Optional metadata (never required by the ML feature extractor)
    is_detected: bool = True
    jersey_number: int | None = None
    name: str | None = None

    def rotated_180(self) -> PlayerState:
        """Rotate 180 degrees around the center spot (right-to-left -> left-to-right)."""
        return PlayerState(
            id=self.id,
            team=self.team,
            x=-self.x,
            y=-self.y,
            vx=-self.vx,
            vy=-self.vy,
            is_detected=self.is_detected,
            jersey_number=self.jersey_number,
            name=self.name,
        )


@dataclass(slots=True)
class BallState:
    """Canonical ball state on the 105m x 68m pitch."""

    x: float
    y: float
    z: float | None = None
    vx: float = 0.0
    vy: float = 0.0

    def rotated_180(self) -> BallState:
        """Rotate 180 degrees around the center spot."""
        return BallState(
            x=-self.x,
            y=-self.y,
            z=self.z,
            vx=-self.vx,
            vy=-self.vy,
        )


@dataclass(slots=True)
class FrameState:
    """Single canonical tracking frame — the core interface between Part A and Part B.

    Both open tracking data (Part A) and broadcast CV tracking (Part B) emit
    `FrameState` objects. Inference (`predict_pass_options`) and visualization
    (`render_frame`) consume `FrameState` exclusively.
    """

    frame_id: int
    timestamp: float
    players: list[PlayerState]
    ball: BallState | None
    carrier_id: PlayerId | None = None
    attacking_direction: AttackingDirection = "left_to_right"
    # Optional display / provenance metadata
    period: int | None = None
    match_id: str | None = None
    camera_polygon: list[tuple[float, float]] | None = None

    def get_carrier(self) -> PlayerState | None:
        """Return the PlayerState matching `carrier_id`, if present in this frame."""
        if self.carrier_id is None:
            return None
        for p in self.players:
            if p.id == self.carrier_id:
                return p
        return None

    def get_teammates(
        self,
        *,
        detected_only: bool = False,
    ) -> list[PlayerState]:
        """Return all teammates of the ball carrier present in this frame."""
        carrier = self.get_carrier()
        if carrier is None:
            return []
        return [
            p
            for p in self.players
            if p.team == carrier.team
            and p.id != carrier.id
            and (not detected_only or p.is_detected)
        ]

    def get_opponents(
        self,
        *,
        detected_only: bool = False,
    ) -> list[PlayerState]:
        """Return all opponents of the ball carrier present in this frame."""
        carrier = self.get_carrier()
        if carrier is None:
            return []
        return [
            p
            for p in self.players
            if p.team != carrier.team and (not detected_only or p.is_detected)
        ]

    def normalized_left_to_right(self) -> FrameState:
        """Return a FrameState where the possessing team attacks left-to-right (+x)."""
        if self.attacking_direction == "left_to_right":
            return self
        rot_poly = (
            [(-px, -py) for px, py in self.camera_polygon]
            if self.camera_polygon is not None
            else None
        )
        return FrameState(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            players=[p.rotated_180() for p in self.players],
            ball=self.ball.rotated_180() if self.ball is not None else None,
            carrier_id=self.carrier_id,
            attacking_direction="left_to_right",
            period=self.period,
            match_id=self.match_id,
            camera_polygon=rot_poly,
        )

    def to_dict(self) -> dict:
        """JSON-serializable dictionary representation."""
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "carrier_id": self.carrier_id,
            "attacking_direction": self.attacking_direction,
            "period": self.period,
            "match_id": self.match_id,
            "ball": (
                {
                    "x": self.ball.x,
                    "y": self.ball.y,
                    "z": self.ball.z,
                    "vx": self.ball.vx,
                    "vy": self.ball.vy,
                }
                if self.ball is not None
                else None
            ),
            "players": [
                {
                    "id": p.id,
                    "team": p.team,
                    "x": p.x,
                    "y": p.y,
                    "vx": p.vx,
                    "vy": p.vy,
                    "is_detected": p.is_detected,
                    "jersey_number": p.jersey_number,
                    "name": p.name,
                }
                for p in self.players
            ],
            "camera_polygon": self.camera_polygon,
        }

    @classmethod
    def from_dict(cls, data: dict) -> FrameState:
        """Reconstruct a FrameState from its dictionary representation."""
        ball_d = data.get("ball")
        ball = (
            BallState(
                x=float(ball_d["x"]),
                y=float(ball_d["y"]),
                z=float(ball_d["z"]) if ball_d.get("z") is not None else None,
                vx=float(ball_d.get("vx", 0.0)),
                vy=float(ball_d.get("vy", 0.0)),
            )
            if ball_d is not None
            else None
        )
        players = [
            PlayerState(
                id=p["id"],
                team=str(p["team"]),
                x=float(p["x"]),
                y=float(p["y"]),
                vx=float(p.get("vx", 0.0)),
                vy=float(p.get("vy", 0.0)),
                is_detected=bool(p.get("is_detected", True)),
                jersey_number=p.get("jersey_number"),
                name=p.get("name"),
            )
            for p in data.get("players", [])
        ]
        poly_raw = data.get("camera_polygon")
        poly = [(float(pt[0]), float(pt[1])) for pt in poly_raw] if poly_raw else None
        return cls(
            frame_id=int(data["frame_id"]),
            timestamp=float(data["timestamp"]),
            players=players,
            ball=ball,
            carrier_id=data.get("carrier_id"),
            attacking_direction=data.get("attacking_direction", "left_to_right"),
            period=data.get("period"),
            match_id=data.get("match_id"),
            camera_polygon=poly,
        )


@dataclass(slots=True)
class PassEvent:
    """Ground-truth pass event extracted from match event data."""

    event_id: str
    match_id: str
    period: int
    pass_frame: int          # Frame when the pass is released (end of passer's possession)
    decision_frame: int      # Pre-pass snapshot frame (~0.2-0.3s before release)
    timestamp: float         # Timestamp at pass_frame (seconds)
    passer_id: PlayerId
    receiver_id: PlayerId    # Targeted teammate ID
    team: str
    attacking_direction: AttackingDirection
    outcome: str             # e.g., "successful", "unsuccessful"
    possession_start_frame: int | None = None
    reception_frame: int | None = None


@dataclass(slots=True)
class TeamVisualStyle:
    """Visual styling metadata for rendering teams on the 2D radar."""

    team_id: str
    name: str
    acronym: str
    primary_color: str = "#2563EB"
    number_color: str = "#FFFFFF"
    edge_color: str = "#FFFFFF"


@dataclass(slots=True)
class MatchMetadata:
    """Normalized metadata for a single match."""

    match_id: str
    home_team: TeamVisualStyle
    away_team: TeamVisualStyle
    home_attacking_by_period: dict[int, AttackingDirection] = field(default_factory=dict)
    fps: float = 10.0
    pitch_length: float = 105.0
    pitch_width: float = 68.0
    date_time: str | None = None
    score: tuple[int, int] | None = None

    def attacking_direction_for(self, team_id: str, period: int) -> AttackingDirection:
        """Return the attacking direction of `team_id` in `period`."""
        home_dir = self.home_attacking_by_period.get(period, "left_to_right")
        if str(team_id) == str(self.home_team.team_id):
            return home_dir
        return "right_to_left" if home_dir == "left_to_right" else "left_to_right"

    def team_styles_map(self) -> dict[str, TeamVisualStyle]:
        return {
            self.home_team.team_id: self.home_team,
            self.away_team.team_id: self.away_team,
        }


def filter_detected_players(players: Sequence[PlayerState]) -> list[PlayerState]:
    """Helper to select only actively detected (broadcast-visible) players."""
    return [p for p in players if p.is_detected]
