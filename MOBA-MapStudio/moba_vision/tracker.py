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
    hits: int = 1
    misses: int = 0
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=60))

    def update(self, detection: Detection, now: float) -> None:
        cx, cy = detection.center
        self.bbox = (detection.x1, detection.y1, detection.x2, detection.y2)
        self.kalman.update(cx, cy)
        self.confidence = 0.75 * self.confidence + 0.25 * detection.confidence
        self.last_seen = now
        self.last_update = now
        self.hits += 1
        self.misses = 0
        self._append_trail()

    def _append_trail(self) -> None:
        x, y = self.kalman.position
        if not self.trail or math.dist((x, y), self.trail[-1]) >= 1.0:
            self.trail.append((x, y))

    def as_view(self, now: float) -> TrackView:
        x, y = self.kalman.position
        vx, vy = self.kalman.velocity
        return TrackView(
            track_id=self.track_id,
            team=self.team,
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            confidence=float(np.clip(self.confidence, 0.0, 1.0)),
            missing_s=max(0.0, now - self.last_seen),
            trail=list(self.trail),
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
            track.kalman.predict(dt)
            track.last_update = now
            track.misses += 1

        candidates: list[tuple[float, int, int]] = []
        width = max(1, max((d.x2 for d in detections), default=1))
        height = max(1, max((d.y2 for d in detections), default=1))
        max_distance = max(12.0, min(width, height) * float(self.config.track_max_distance_frac))

        for detection_index, detection in enumerate(detections):
            dx, dy = detection.center
            for track in self.tracks.values():
                if track.team != detection.team:
                    continue
                tx, ty = track.kalman.position
                distance = math.hypot(dx - tx, dy - ty)
                if distance <= max_distance:
                    candidates.append((distance, track.track_id, detection_index))

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_id, detection_index in sorted(candidates, key=lambda item: item[0]):
            if track_id in matched_tracks or detection_index in matched_detections:
                continue
            self.tracks[track_id].update(detections[detection_index], now)
            matched_tracks.add(track_id)
            matched_detections.add(detection_index)

        for detection_index, detection in enumerate(detections):
            if detection_index in matched_detections:
                continue
            cx, cy = detection.center
            track = Track(
                track_id=self._next_id,
                team=detection.team,
                bbox=(detection.x1, detection.y1, detection.x2, detection.y2),
                confidence=detection.confidence,
                kalman=KalmanCV(cx, cy),
                created_at=now,
                last_seen=now,
                last_update=now,
                trail=deque([(cx, cy)], maxlen=int(self.config.trail_length)),
            )
            track.trail.clear()
            track.trail.append((cx, cy))
            self.tracks[self._next_id] = track
            self._next_id += 1

        stale_ids = [
            track_id
            for track_id, track in self.tracks.items()
            if now - track.last_seen > float(self.config.track_max_missing_s)
        ]
        for track_id in stale_ids:
            del self.tracks[track_id]

        return self._visible_tracks(now)

    def _visible_tracks(self, now: float) -> list[Track]:
        confirmed = [
            track
            for track in self.tracks.values()
            if track.hits >= int(getattr(self.config, "min_confirmed_hits", 4))
            and (self.config.show_allies or track.team in ("enemy", "self"))
        ]
        confirmed = self._suppress_duplicate_tracks(confirmed, now)
        limited: list[Track] = []
        team_limit = int(getattr(self.config, "max_tracks_per_team", 5))
        for team in ("enemy", "ally", "self"):
            team_tracks = [track for track in confirmed if track.team == team]
            team_tracks.sort(
                key=lambda track: (track.hits, track.confidence, -max(0.0, now - track.last_seen)),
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
        for track in sorted(tracks, key=lambda item: (item.hits, item.confidence), reverse=True):
            tx, ty = track.kalman.position
            duplicate = False
            for other in kept:
                if other.team != track.team:
                    continue
                ox, oy = other.kalman.position
                if math.hypot(tx - ox, ty - oy) < 9.0:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(track)
        return kept

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1

