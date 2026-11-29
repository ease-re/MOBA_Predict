from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .types import Detection, TrackView


WINDOW_SECONDS = 0.22
ALLY_HOLD_SECONDS = 0.35
TRACK_MEMORY_SECONDS = 0.70
MAX_PER_SIDE = 5


@dataclass
class _Sample:
    time: float
    x: float
    y: float
    confidence: float
    appearance: np.ndarray | None
    detection: Detection


@dataclass
class _Hero:
    track_id: int
    side: str
    team: str
    samples: deque[_Sample] = field(default_factory=lambda: deque(maxlen=5))
    last_seen: float = 0.0

    def position(self, now: float) -> tuple[float, float]:
        active = [sample for sample in self.samples if now - sample.time <= WINDOW_SECONDS]
        if not active:
            sample = self.samples[-1]
            return sample.x, sample.y
        if len(active) == 1:
            return active[0].x, active[0].y

        # Fit a local motion line through the short observation window. Robust
        # residual weights keep one bad frame from pulling the marker away.
        position_time = min(now, self.last_seen + 0.12) if now - self.last_seen > 1e-6 else now
        times = np.asarray([sample.time - position_time for sample in active], dtype=np.float64)
        points = np.asarray([[sample.x, sample.y] for sample in active], dtype=np.float64)
        base_weights = np.asarray([
            max(0.05, sample.confidence) * math.exp(-max(0.0, now - sample.time) / 0.10)
            for sample in active
        ], dtype=np.float64)
        weights = base_weights.copy()
        slope = np.zeros(2, dtype=np.float64)
        estimate = points[-1].copy()
        for _ in range(3):
            total = max(1e-9, float(weights.sum()))
            mean_t = float(np.dot(weights, times) / total)
            mean_point = np.sum(points * weights[:, None], axis=0) / total
            centered_t = times - mean_t
            variance_t = float(np.dot(weights, centered_t * centered_t))
            if variance_t <= 1e-9:
                slope = np.zeros(2, dtype=np.float64)
            else:
                slope = np.sum((points - mean_point) * (weights * centered_t)[:, None], axis=0) / variance_t
            speed = float(np.linalg.norm(slope))
            if speed > 70.0:
                slope *= 70.0 / speed
            estimate = np.sum((points - times[:, None] * slope) * weights[:, None], axis=0) / total
            residuals = np.linalg.norm(points - (estimate + times[:, None] * slope), axis=1)
            median = float(np.median(residuals))
            scale = max(0.8, 1.4826 * float(np.median(np.abs(residuals - median))))
            huber = np.minimum(1.0, (1.5 * scale) / np.maximum(residuals, 1e-6))
            weights = base_weights * huber

        # Anchor the fit slightly toward the latest actual observation so the
        # displayed point follows a turning hero without adding visible lag.
        estimate = 0.72 * estimate + 0.28 * points[-1]
        if now - self.last_seen > 1e-6:
            # During a brief ally dropout, extrapolate only 120 ms; the marker
            # then stays at that bounded estimate until the short hold expires.
            ahead = min(0.12, max(0.0, now - self.last_seen))
            latest = points[-1]
            max_step = 70.0 * ahead
            delta = estimate - latest
            distance = float(np.linalg.norm(delta))
            if distance > max_step > 0.0:
                estimate = latest + delta * (max_step / distance)
        return float(estimate[0]), float(estimate[1])

    def appearance(self) -> np.ndarray | None:
        vectors = [sample.appearance for sample in self.samples if sample.appearance is not None]
        if not vectors:
            return None
        result = np.mean(np.stack(vectors[-3:]), axis=0)
        norm = float(np.linalg.norm(result))
        return result / norm if norm > 1e-9 else None


class ShortWindowHeroConsensus:
    """Fuse a few adjacent image detections without long-range trajectory state."""

    def __init__(self):
        self._heroes: dict[str, list[_Hero]] = {"ally": [], "enemy": []}
        self._next_id = 1

    def reset(self) -> None:
        self._heroes = {"ally": [], "enemy": []}
        self._next_id = 1

    @staticmethod
    def _side(team: str) -> str:
        return "enemy" if team == "enemy" else "ally"

    @staticmethod
    def _appearance(image: np.ndarray, detection: Detection) -> np.ndarray | None:
        height, width = image.shape[:2]
        cx, cy = detection.center
        radius = max(4.0, min(detection.width, detection.height) * 0.31)
        x0, x1 = max(0, int(cx - radius)), min(width, int(cx + radius + 1))
        y0, y1 = max(0, int(cy - radius)), min(height, int(cy + radius + 1))
        crop = image[y0:y1, x0:x1]
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).reshape(-1).astype(np.float32)
        total = float(hist.sum())
        if total <= 1e-9:
            return None
        hist /= total
        hist = np.sqrt(hist)
        norm = float(np.linalg.norm(hist))
        return hist / norm if norm > 1e-9 else None

    @staticmethod
    def _appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
        if a is None or b is None:
            return 0.35
        similarity = float(np.clip(np.dot(a, b), 0.0, 1.0))
        return 1.0 - similarity

    @staticmethod
    def _predicted_position(hero: _Hero, now: float) -> tuple[float, float]:
        latest = hero.samples[-1]
        if len(hero.samples) < 2:
            return latest.x, latest.y
        previous = hero.samples[-2]
        dt = latest.time - previous.time
        if dt <= 1e-3:
            return latest.x, latest.y
        vx = (latest.x - previous.x) / dt
        vy = (latest.y - previous.y) / dt
        speed = math.hypot(vx, vy)
        if speed > 70.0:
            vx *= 70.0 / speed
            vy *= 70.0 / speed
        ahead = min(0.12, max(0.0, now - latest.time))
        return latest.x + vx * ahead, latest.y + vy * ahead

    def _pair_cost(self, hero: _Hero, detection: Detection, appearance: np.ndarray | None, now: float) -> float | None:
        elapsed = max(0.0, now - hero.last_seen)
        px, py = self._predicted_position(hero, now)
        distance = math.hypot(detection.center[0] - px, detection.center[1] - py)
        gate = min(16.0, max(6.0, 4.0 + 60.0 * elapsed))
        if distance > gate:
            return None
        appearance_distance = self._appearance_distance(hero.appearance(), appearance)
        if appearance_distance > 0.72 and distance > gate * 0.45:
            return None
        return 0.67 * (distance / gate) + 0.33 * appearance_distance

    def _assign(self, heroes: list[_Hero], detections: list[Detection], appearances: list[np.ndarray | None], now: float) -> dict[int, int]:
        """Exact small-set assignment; at most five tracks are considered per side."""
        if not heroes or not detections:
            return {}
        costs = [
            [self._pair_cost(hero, detection, appearances[j], now) for j, detection in enumerate(detections)]
            for hero in heroes
        ]
        best_cost = float("inf")
        best_assignment: dict[int, int] = {}

        def visit(track_index: int, used: set[int], assignment: dict[int, int], total: float) -> None:
            nonlocal best_cost, best_assignment
            if total >= best_cost:
                return
            if track_index >= len(heroes):
                best_cost = total
                best_assignment = dict(assignment)
                return
            # Leaving one track unmatched has a small cost. A plausible visual match wins;
            # a distant or appearance-inconsistent candidate is left for a new observation.
            visit(track_index + 1, used, assignment, total + 0.78)
            for detection_index, cost in enumerate(costs[track_index]):
                if detection_index in used or cost is None or cost >= 0.78:
                    continue
                used.add(detection_index)
                assignment[track_index] = detection_index
                visit(track_index + 1, used, assignment, total + cost)
                assignment.pop(track_index, None)
                used.remove(detection_index)

        visit(0, set(), {}, 0.0)
        return best_assignment

    def update(self, detections: list[Detection], canonical_image: np.ndarray, now: float) -> list[TrackView]:
        detections_by_side = {
            side: [item for item in detections if self._side(item.team) == side]
            for side in ("ally", "enemy")
        }
        output: list[TrackView] = []
        for side in ("ally", "enemy"):
            heroes = self._heroes[side]
            retention = TRACK_MEMORY_SECONDS if side == "ally" else 0.28
            heroes[:] = [hero for hero in heroes if now - hero.last_seen <= retention]
            current = detections_by_side[side]
            appearances = [self._appearance(canonical_image, item) for item in current]
            assignment = self._assign(heroes, current, appearances, now)
            matched_detections = set(assignment.values())
            matched_heroes = set(assignment)

            for hero_index, detection_index in assignment.items():
                hero = heroes[hero_index]
                detection = current[detection_index]
                x, y = detection.center
                hero.samples.append(_Sample(now, float(x), float(y), float(detection.confidence), appearances[detection_index], detection))
                hero.last_seen = now
                hero.team = detection.team

            for detection_index, detection in enumerate(current):
                if detection_index in matched_detections:
                    continue
                if len(heroes) >= MAX_PER_SIDE:
                    replaceable = [
                        (index, hero) for index, hero in enumerate(heroes)
                        if index not in matched_heroes and now - hero.last_seen > 0.12
                    ]
                    if not replaceable:
                        continue
                    victim_index, _ = min(replaceable, key=lambda pair: (pair[1].last_seen, pair[1].samples[-1].confidence))
                    heroes.pop(victim_index)
                    # Indices in this frame's assignment refer to the pre-eviction list.
                    matched_heroes = {index - 1 if index > victim_index else index for index in matched_heroes if index != victim_index}
                hero = _Hero(track_id=self._next_id, side=side, team=detection.team, last_seen=now)
                hero.samples.append(_Sample(now, *detection.center, float(detection.confidence), appearances[detection_index], detection))
                heroes.append(hero)
                self._next_id += 1

            for hero in heroes:
                missing = max(0.0, now - hero.last_seen)
                observed_now = missing <= 1e-6
                if side == "enemy" and not observed_now:
                    continue
                if side == "ally" and missing > ALLY_HOLD_SECONDS:
                    continue
                recent = [sample for sample in hero.samples if now - sample.time <= WINDOW_SECONDS]
                evidence = recent or [hero.samples[-1]]
                if observed_now and len(evidence) < 2 and evidence[-1].confidence < 0.96:
                    continue
                x, y = hero.position(now)
                confidence = evidence[-1].confidence if observed_now else evidence[-1].confidence * math.exp(-missing / 0.45)
                latest = evidence[-1]
                output.append(TrackView(
                    track_id=hero.track_id,
                    team=hero.team,
                    x=x,
                    y=y,
                    vx=0.0,
                    vy=0.0,
                    confidence=float(confidence),
                    missing_s=missing,
                    trail=[],
                    hero_id=latest.detection.hero_id,
                    hero_name=latest.detection.hero_name,
                    state="visible" if observed_now else "coasting",
                    is_recalling=latest.detection.recall_score >= 0.58 and missing <= ALLY_HOLD_SECONDS,
                ))

        return sorted(output, key=lambda item: (item.team == "enemy", item.y, item.x))
