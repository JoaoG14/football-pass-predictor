"""Debounced ball-possession attribution, pass-transition detection & attacking direction."""

from __future__ import annotations

import math
from dataclasses import dataclass

from soccer_pass.schema import AttackingDirection, BallState, PlayerId, PlayerState


@dataclass(slots=True)
class DetectedPassEvent:
    """Pass event inferred from broadcast possession transitions (carrier A -> B on same team)."""

    pass_frame: int
    reception_frame: int
    passer_id: PlayerId
    receiver_id: PlayerId
    team: str
    passer_xy: tuple[float, float]
    receiver_xy: tuple[float, float]
    distance_m: float


class PossessionTracker:
    """Hysteresis-debounced ball-carrier and pass-transition detector.

    Prevents flickering during close duels or mid-pass ball flight:
      - A new player must remain the closest player within `acquire_dist_m` for
        `min_acquire_frames` consecutive frames (or be within `instant_acquire_dist_m`
        with low ball speed) to gain possession.
      - Once a player holds possession, they retain it until the ball exceeds
        `release_dist_m` (ball released into flight) or another player acquires it.
      - When possession transitions from `passer_id` to `receiver_id` on the same team
        within `max_pass_flight_sec` and `>= min_pass_distance_m`, a `DetectedPassEvent`
        is emitted.
    """

    def __init__(
        self,
        *,
        fps: float = 25.0,
        acquire_dist_m: float = 2.8,
        instant_acquire_dist_m: float = 1.4,
        release_dist_m: float = 3.6,
        min_acquire_frames: int = 3,
        max_missing_ball_hold_frames: int = 6,
        max_pass_flight_sec: float = 3.2,
        min_pass_distance_m: float = 3.5,
        max_acquire_rel_speed_mps: float = 15.0,
    ) -> None:
        self.fps = float(fps)
        self.acquire_dist_m = float(acquire_dist_m)
        self.instant_acquire_dist_m = float(instant_acquire_dist_m)
        self.release_dist_m = float(release_dist_m)
        self.min_acquire_frames = int(min_acquire_frames)
        self.max_missing_ball_hold_frames = int(max_missing_ball_hold_frames)
        self.max_pass_flight_frames = int(round(max_pass_flight_sec * self.fps))
        self.min_pass_distance_m = float(min_pass_distance_m)
        self.max_acquire_rel_speed_mps = float(max_acquire_rel_speed_mps)

        self._carrier_id: PlayerId | None = None
        self._carrier_team: str | None = None
        self._carrier_last_xy: tuple[float, float] | None = None
        self._carrier_last_frame: int = -1

        self._candidate_id: PlayerId | None = None
        self._candidate_streak: int = 0
        self._missing_ball_streak: int = 0

        # Memory of the most recent confirmed carrier for detecting pass A -> B
        self._last_passer_id: PlayerId | None = None
        self._last_passer_team: str | None = None
        self._last_passer_xy: tuple[float, float] | None = None
        self._last_passer_frame: int = -1

    def reset(self) -> None:
        self._carrier_id = None
        self._carrier_team = None
        self._carrier_last_xy = None
        self._carrier_last_frame = -1
        self._candidate_id = None
        self._candidate_streak = 0
        self._missing_ball_streak = 0
        self._last_passer_id = None
        self._last_passer_team = None
        self._last_passer_xy = None
        self._last_passer_frame = -1

    def update(
        self,
        frame_id: int,
        players: list[PlayerState],
        ball: BallState | None,
    ) -> tuple[PlayerId | None, DetectedPassEvent | None]:
        """Update possession state for `frame_id`; return `(carrier_id, optional_pass_event)`."""
        player_map = {p.id: p for p in players}

        if ball is None or not players:
            self._missing_ball_streak += 1
            if self._missing_ball_streak > self.max_missing_ball_hold_frames:
                self._release_current_carrier()
            # Ensure carrier still exists in current frame
            if self._carrier_id is not None and self._carrier_id not in player_map:
                self._release_current_carrier()
            return self._carrier_id, None

        self._missing_ball_streak = 0
        ball_speed = math.hypot(ball.vx, ball.vy)

        # Find nearest player to the ball
        nearest = min(players, key=lambda p: math.hypot(p.x - ball.x, p.y - ball.y))
        nearest_dist = math.hypot(nearest.x - ball.x, nearest.y - ball.y)

        # Check whether the current carrier still has the ball
        if self._carrier_id is not None:
            curr = player_map.get(self._carrier_id)
            if curr is None:
                self._release_current_carrier()
            else:
                curr_dist = math.hypot(curr.x - ball.x, curr.y - ball.y)
                if curr_dist <= self.release_dist_m:
                    self._carrier_last_xy = (curr.x, curr.y)
                    self._carrier_last_frame = frame_id
                else:
                    # Ball has clearly left the carrier -> enter flight state
                    self._release_current_carrier()

        # Evaluate candidate acquisition (ignore bystanders while a fast pass zips past them)
        detected_pass: DetectedPassEvent | None = None
        rel_ball_speed = math.hypot(ball.vx - nearest.vx, ball.vy - nearest.vy)
        if nearest_dist <= self.acquire_dist_m and rel_ball_speed <= self.max_acquire_rel_speed_mps:
            if nearest.id == self._carrier_id:
                self._candidate_id = None
                self._candidate_streak = 0
            else:
                if nearest.id == self._candidate_id:
                    self._candidate_streak += 1
                else:
                    self._candidate_id = nearest.id
                    self._candidate_streak = 1

                fast_acquire = (
                    nearest_dist <= self.instant_acquire_dist_m
                    and ball_speed < 14.0
                    and self._candidate_streak >= max(1, self.min_acquire_frames - 1)
                )
                # Switch carrier if no active carrier, or candidate clearly beats current carrier
                can_switch = self._carrier_id is None
                if not can_switch and self._carrier_id in player_map:
                    curr_p = player_map[self._carrier_id]
                    curr_d = math.hypot(curr_p.x - ball.x, curr_p.y - ball.y)
                    if nearest_dist + 0.6 < curr_d:
                        can_switch = True

                if can_switch and (self._candidate_streak >= self.min_acquire_frames or fast_acquire):
                    # Save outgoing carrier as passer if switching directly without flight gap
                    if self._carrier_id is not None and self._carrier_id != nearest.id:
                        self._release_current_carrier()

                    # Check if this acquisition completes a same-team pass
                    if (
                        self._last_passer_id is not None
                        and self._last_passer_id != nearest.id
                        and self._last_passer_team == nearest.team
                        and self._last_passer_xy is not None
                        and 0 < (frame_id - self._last_passer_frame) <= self.max_pass_flight_frames
                    ):
                        pass_dist = math.hypot(
                            nearest.x - self._last_passer_xy[0],
                            nearest.y - self._last_passer_xy[1],
                        )
                        if pass_dist >= self.min_pass_distance_m:
                            detected_pass = DetectedPassEvent(
                                pass_frame=self._last_passer_frame,
                                reception_frame=frame_id,
                                passer_id=self._last_passer_id,
                                receiver_id=nearest.id,
                                team=nearest.team,
                                passer_xy=self._last_passer_xy,
                                receiver_xy=(nearest.x, nearest.y),
                                distance_m=pass_dist,
                            )

                    self._carrier_id = nearest.id
                    self._carrier_team = nearest.team
                    self._carrier_last_xy = (nearest.x, nearest.y)
                    self._carrier_last_frame = frame_id
                    self._candidate_id = None
                    self._candidate_streak = 0
        else:
            self._candidate_id = None
            self._candidate_streak = 0

        return self._carrier_id, detected_pass

    def _release_current_carrier(self) -> None:
        if self._carrier_id is not None:
            self._last_passer_id = self._carrier_id
            self._last_passer_team = self._carrier_team
            self._last_passer_xy = self._carrier_last_xy
            self._last_passer_frame = self._carrier_last_frame
        self._carrier_id = None
        self._carrier_team = None


def infer_attacking_directions(
    team_ids: tuple[str, str],
    outfield_x_by_team: dict[str, list[float]],
    goalkeeper_xs: list[tuple[float, str | None]] | None = None,
    override_team0_dir: AttackingDirection | None = None,
) -> dict[str, AttackingDirection]:
    """Determine attacking direction (`left_to_right` vs `right_to_left`) for both teams.

    Priority:
      1. Explicit CLI override (`override_team0_dir`).
      2. Goalkeeper side if a goalkeeper with known team or clear defending half is observed.
      3. Mean outfield x-coordinate (deeper team defends the side where its players cluster).
    """
    t0, t1 = team_ids
    if override_team0_dir is not None:
        t0_dir: AttackingDirection = override_team0_dir
        t1_dir: AttackingDirection = "right_to_left" if t0_dir == "left_to_right" else "left_to_right"
        return {t0: t0_dir, t1: t1_dir}

    # Check goalkeeper hints if team was already identified
    if goalkeeper_xs:
        for gx, gk_team in goalkeeper_xs:
            if gk_team in (t0, t1) and abs(gx) > 25.0:
                # Goalkeeper at x < 0 defends left goal -> team attacks left_to_right
                gk_dir: AttackingDirection = "left_to_right" if gx < 0.0 else "right_to_left"
                other = t1 if gk_team == t0 else t0
                other_dir: AttackingDirection = "right_to_left" if gk_dir == "left_to_right" else "left_to_right"
                return {gk_team: gk_dir, other: other_dir}

    # Compare mean x positions of outfield players: team with lower mean x typically
    # has its defensive line on the left -> attacks left_to_right
    xs0 = outfield_x_by_team.get(t0) or [0.0]
    xs1 = outfield_x_by_team.get(t1) or [0.0]
    mean0 = sum(xs0) / len(xs0)
    mean1 = sum(xs1) / len(xs1)
    if mean0 <= mean1:
        return {t0: "left_to_right", t1: "right_to_left"}
    return {t0: "right_to_left", t1: "left_to_right"}
