from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import AppConfig
from .types import Detection, TrackView


class KalmanCV:
    """Constant-velocity Kalman filter with observation dropout support."""

    def __init__(self, x: float, y: float):
        self.x = np.array([x, y, 0.0, 0.0], dtype=np.float32)
        self.P = np.diag([20.0, 20.0, 120.0, 120.0]).astype(np.float32)
        self._last_predict = time.monotonic()

    def predict(self, dt: float | None = None) -> None:
        now = time.monotonic()
        if dt is None:
            dt = max(1e-3, now - self._last_predict)
        dt = float(np.clip(dt, 1e-3, 0.5))
        self._last_predict = now
        F = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        q = 0.6 * 40.0
        Q = q * np.array(
            [
                [dt**4 / 4, 0, dt**3 / 2, 0],
                [0, dt**4 / 4, 0, dt**3 / 2],
                [dt**3 / 2, 0, dt**2, 0],
                [0, dt**3 / 2, 0, dt**2],
            ],
            dtype=np.float32,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, x: float, y: float) -> None:
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        R = np.diag([7.0, 7.0]).astype(np.float32)
        z = np.array([x, y], dtype=np.float32)
        innovation = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.P = (np.eye(4, dtype=np.float32) - K @ H) @ self.P
        speed = float(np.hypot(self.x[2], self.x[3]))
        if speed > 70.0:
            self.x[2:] *= 70.0 / speed

    @property
    def position(self) -> tuple[float, float]:
        return float(self.x[0]), float(self.x[1])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self.x[2]), float(self.x[3])


@dataclass
class Track:
    track_id: int
    team: str
    bbox: tuple[float, float, float, float]
    confidence: float
    kalman: KalmanCV
    created_at: float
    last_seen: float
    last_update: float
    last_observed_position: tuple[float, float] = (0.0, 0.0)
    detector_track_id: int | None = None
    hits: int = 1
    misses: int = 0
    hero_id: int | None = None
    hero_name: str | None = None
    identity_votes: dict[int, float] = field(default_factory=dict)
    recall_hits: int = 0
    recall_misses: int = 0
    last_recall_seen: float = 0.0
    is_recalling: bool = False
    render_coast_s: float = 0.35
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))

    def update(self, detection: Detection, now: float) -> None:
        cx, cy = detection.center
        prior_x, prior_y = self.kalman.position
        dt = max(1e-3, now - self.last_seen)
        delta_x, delta_y = cx - prior_x, cy - prior_y
        delta = math.hypot(delta_x, delta_y)
        # Keep a conservative measurement guard in the color/shape fallback.
        # It prevents a single stray ring fit from dragging a track across the map.
        same_detector_track = (
            detection.detector_track_id is not None
            and detection.detector_track_id == self.detector_track_id
        )
        if not same_detector_track:
            max_observation_step = max(4.0, min(8.0, 2.0 + 80.0 * dt))
            if delta > max_observation_step:
                ratio = max_observation_step / delta
                cx = prior_x + delta_x * ratio
                cy = prior_y + delta_y * ratio
        self.bbox = (detection.x1, detection.y1, detection.x2, detection.y2)
        self.kalman.update(cx, cy)
        self.confidence = 0.75 * self.confidence + 0.25 * detection.confidence
        self.last_seen = now
        self.last_update = now
        self.last_observed_position = (cx, cy)
        if detection.detector_track_id is not None:
            self.detector_track_id = detection.detector_track_id
        self.hits += 1
        self.misses = 0
        self.observe_identity(detection)
        self.observe_recall(detection, now)
        self._append_trail()

    def observe_recall(self, detection: Detection, now: float) -> None:
        if detection.recall_score >= 0.58:
            self.recall_hits += 1
            self.recall_misses = 0
            self.last_recall_seen = now
            if self.recall_hits >= 2 or detection.recall_score >= 0.82:
                self.is_recalling = True
        else:
            self.recall_hits = 0
            self.recall_misses += 1
            if self.recall_misses >= 3:
                self.is_recalling = False

    def observe_identity(self, detection: Detection) -> None:
        if detection.hero_id is None or detection.identity_score < 0.66:
            return
        hero_id = int(detection.hero_id)
        self.identity_votes[hero_id] = self.identity_votes.get(hero_id, 0.0) + float(detection.identity_score)
        ranked = sorted(self.identity_votes.items(), key=lambda item: item[1], reverse=True)
        winner_id, winner_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        # Require repeated evidence, or a decisive winner over competing matches.
        if winner_score >= 1.20 and (runner_up <= 1e-6 or winner_score >= runner_up * 1.18):
            self.hero_id = winner_id
            self.hero_name = detection.hero_name if winner_id == hero_id else self.hero_name

    def _append_trail(self) -> None:
        x, y = self.kalman.position
        if not self.trail or math.dist((x, y), self.trail[-1]) >= 1.0:
            self.trail.append((x, y))

    def as_view(self, now: float) -> TrackView:
        missing_s = max(0.0, now - self.last_seen)
        if missing_s <= self.render_coast_s:
            x, y = self.kalman.position
            vx, vy = self.kalman.velocity
            state = "visible" if missing_s <= 0.08 else "coasting"
        else:
            x, y = self.last_observed_position
            vx, vy = 0.0, 0.0
            state = "not_visible"
        return TrackView(
            track_id=self.track_id,
            team=self.team,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            confidence=float(np.clip(self.confidence, 0.0, 1.0)),
            missing_s=missing_s,
            trail=list(self.trail),
            hero_id=self.hero_id,
            hero_name=self.hero_name,
            state=state,
            is_recalling=self.is_recalling and missing_s <= self.render_coast_s,
        )


class MultiObjectTracker:
    def __init__(self, config: AppConfig):
        self.config = config
        self.tracks: dict[int, Track] = {}
        self._next_id = 1

    def update(self, detections: list[Detection], now: float | None = None, bounds: tuple[int, int] | None = None) -> list[Track]:
        now = now if now is not None else time.monotonic()

        for track in self.tracks.values():
            dt = max(1e-3, now - track.last_update)
            # Preserve a bounded internal motion estimate through brief
            # detector dropouts. Stale tracks are still hidden from rendering.
            speed = math.hypot(float(track.kalman.x[2]), float(track.kalman.x[3]))
            max_speed = 70.0
            if speed > max_speed:
                track.kalman.x[2:] *= max_speed / speed
            track.kalman.predict(dt)
            track.last_update = now
            track.misses += 1

        if bounds is not None:
            width, height = max(1, int(bounds[0])), max(1, int(bounds[1]))
        else:
            width = max(1, max((d.x2 for d in detections), default=1))
            height = max(1, max((d.y2 for d in detections), default=1))
        max_distance = max(12.0, min(width, height) * float(self.config.track_max_distance_frac))

        candidates: list[tuple[float, int, int]] = []
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for detection_index, detection in enumerate(detections):
            dx, dy = detection.center
            for track in self.tracks.values():
                if track.team != detection.team:
                    continue
                retention = float(
                    getattr(
                        self.config,
                        "ally_track_retention_s" if track.team in ("ally", "self") else "enemy_track_retention_s",
                        3.0 if track.team in ("ally", "self") else 12.0,
                    )
                )
                if now - track.last_seen > retention:
                    continue
                if detection.detector_track_id is not None:
                    if track.detector_track_id == detection.detector_track_id:
                        candidates.append((-1.0, track.track_id, detection_index))
                    continue
                tx, ty = track.kalman.position
                distance = math.hypot(dx - tx, dy - ty)
                elapsed = max(1e-3, now - track.last_seen)
                # Grow the local association gate with time since the last
                # observation, but never beyond the configured map fraction.
                association_gate = min(max_distance, 8.0 + 65.0 * elapsed)
                if distance <= association_gate:
                    candidates.append((distance, track.track_id, detection_index))

        for _, track_id, detection_index in sorted(candidates, key=lambda item: item[0]):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            self.tracks[track_id].update(detections[detection_index], now)
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for track_id in tuple(matched_tracks):
            track = self.tracks.get(track_id)
            if track is not None and track.hits >= int(getattr(self.config, "min_confirmed_hits", 2)):
                self._prune_team_overflow(track.team, now, keep_track_id=track_id)

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            cx, cy = detection.center
            team_limit = max(1, int(getattr(self.config, "max_tracks_per_team", 5)))
            team_retention = float(
                getattr(
                    self.config,
                    "ally_track_retention_s" if detection.team in ("ally", "self") else "enemy_track_retention_s",
                    3.0 if detection.team in ("ally", "self") else 12.0,
                )
            )
            active_team_tracks = [
                track
                for track in self.tracks.values()
                if track.team == detection.team and now - track.last_seen <= team_retention
            ]
            if len(active_team_tracks) >= team_limit:
                hidden = [
                    track
                    for track in active_team_tracks
                    if now - track.last_seen > float(getattr(self.config, "track_render_coast_s", 0.35))
                ]
                if not hidden or len(active_team_tracks) >= team_limit + 1:
                    # A team cannot have more than five heroes. When all five
                    # tracks are currently observed, an unmatched position is
                    # more likely a bad ring fit than a sixth hero.
                    continue
            track = Track(
                track_id=self._next_id,
                team=detection.team,
                bbox=(detection.x1, detection.y1, detection.x2, detection.y2),
                confidence=detection.confidence,
                kalman=KalmanCV(cx, cy),
                created_at=now,
                last_seen=now,
                last_update=now,
                last_observed_position=(cx, cy),
                detector_track_id=detection.detector_track_id,
                render_coast_s=float(getattr(self.config, "track_render_coast_s", 0.35)),
                trail=deque([(cx, cy)], maxlen=int(self.config.trail_length)),
            )
            track.observe_identity(detection)
            track.observe_recall(detection, now)
            track.trail.clear()
            track.trail.append((cx, cy))
            self.tracks[self._next_id] = track
            self._next_id += 1

        stale_ids = []
        for track_id, track in self.tracks.items():
            retention = float(
                getattr(
                    self.config,
                    "ally_track_retention_s" if track.team in ("ally", "self") else "enemy_track_retention_s",
                    3.0 if track.team in ("ally", "self") else 12.0,
                )
            )
            if now - track.last_seen > retention:
                stale_ids.append(track_id)
        for track_id in stale_ids:
            del self.tracks[track_id]

        return self._visible_tracks(now)

    def _visible_tracks(self, now: float) -> list[Track]:
        confirmed = [
            track
            for track in self.tracks.values()
            if track.hits >= int(getattr(self.config, "min_confirmed_hits", 2))
            and now - track.last_seen <= float(getattr(self.config, "track_render_coast_s", 0.35))
            and (self.config.show_allies or track.team in ("enemy", "self"))
        ]
        confirmed = self._suppress_duplicate_tracks(confirmed, now)
        limited: list[Track] = []
        team_limit = int(getattr(self.config, "max_tracks_per_team", 5))
        for team in ("enemy", "ally", "self"):
            team_tracks = [track for track in confirmed if track.team == team]
            team_tracks.sort(
                key=lambda track: (-max(0.0, now - track.last_seen), track.hits, track.confidence),
                reverse=True,
            )
            limit = 1 if team == "self" else team_limit
            limited.extend(team_tracks[:limit])
        return limited

    def freeze(self, now: float) -> list[Track]:
        """Propagate the current belief without consuming a new observation."""
        for track in self.tracks.values():
            dt = max(1e-3, now - track.last_update)
            track.kalman.predict(dt)
            track.kalman.x[2] *= 0.82
            track.kalman.x[3] *= 0.82
            track.last_update = now
        return self._visible_tracks(now)

    @staticmethod
    def _suppress_duplicate_tracks(tracks: list[Track], now: float) -> list[Track]:
        kept: list[Track] = []
        for track in sorted(tracks, key=lambda item: (item.last_seen, item.hits, item.confidence), reverse=True):
            tx, ty = track.kalman.position
            duplicate = False
            for other in kept:
                if other.team != track.team:
                    continue
                if (
                    track.detector_track_id is not None
                    and other.detector_track_id is not None
                    and track.detector_track_id != other.detector_track_id
                ):
                    # Distinct IDs from the learned tracker represent separate
                    # heroes even when their portraits overlap closely.
                    continue
                ox, oy = other.kalman.position
                if math.hypot(tx - ox, ty - oy) < 5.0:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(track)
        return kept

    def _prune_team_overflow(self, team: str, now: float, keep_track_id: int | None = None) -> None:
        limit = max(1, int(getattr(self.config, "max_tracks_per_team", 5)))
        retention = float(
            getattr(
                self.config,
                "ally_track_retention_s" if team in ("ally", "self") else "enemy_track_retention_s",
                3.0 if team in ("ally", "self") else 12.0,
            )
        )
        coast = float(getattr(self.config, "track_render_coast_s", 0.35))
        team_tracks = [
            track
            for track in self.tracks.values()
            if track.team == team and now - track.last_seen <= retention
        ]
        while len(team_tracks) > limit:
            removable = [track for track in team_tracks if track.track_id != keep_track_id]
            hidden = [track for track in removable if now - track.last_seen > coast]
            pool = hidden or removable or team_tracks
            victim = min(pool, key=lambda track: (track.hits, track.confidence, track.last_seen))
            self.tracks.pop(victim.track_id, None)
            team_tracks.remove(victim)

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

