from __future__ import annotations

import math

import numpy as np

from .config import AppConfig
from .tracker import Track
from .types import PredictionPoint


class ProbabilityPredictor:
    """Constant-velocity belief propagation with uncertainty inflation.

    The output is an occupancy heatmap over the minimap. A fine-tuned sequence
    model can later replace or blend with this baseline while keeping the same
    probabilistic interface.
    """

    def __init__(self, config: AppConfig):
        self.config = config

    def predict(
        self,
        tracks: list[Track],
        shape: tuple[int, int],
        horizon_s: float,
        now: float,
        passability: np.ndarray | None = None,
    ) -> tuple[np.ndarray, list[PredictionPoint]]:
        height, width = shape
        heatmap = np.zeros((height, width), dtype=np.float32)
        points: list[PredictionPoint] = []

        for track in tracks:
            if self.config.predict_enemies_only and track.team != "enemy":
                continue
            x, y = track.kalman.position
            vx, vy = track.kalman.velocity
            speed = math.hypot(vx, vy)
            if speed > 110.0:
                scale = 110.0 / speed
                vx *= scale
                vy *= scale
                speed = 110.0

            decay = 0.82 if horizon_s <= 3.0 else 0.64
            pred_x = x + vx * horizon_s * decay
            pred_y = y + vy * horizon_s * decay
            missing_s = max(0.0, now - track.last_seen)
            confidence = float(track.confidence * math.exp(-missing_s / 3.8))

            sigma_major = 6.0 + 2.2 * horizon_s + 2.4 * missing_s + 0.10 * speed * horizon_s
            sigma_minor = max(4.0, sigma_major * (0.62 - min(0.18, horizon_s * 0.018)))
            angle = math.degrees(math.atan2(vy, vx)) if speed > 1e-3 else 0.0

            self._add_rotated_gaussian(
                heatmap,
                pred_x,
                pred_y,
                sigma_major,
                sigma_minor,
                angle,
                weight=confidence,
            )
            points.append(
                PredictionPoint(
                    track_id=track.track_id,
                    team=track.team,
                    x=pred_x,
                    y=pred_y,
                    sigma_major=sigma_major,
                    sigma_minor=sigma_minor,
                    angle_deg=angle,
                    confidence=confidence,
                )
            )

        if passability is not None and passability.shape == heatmap.shape:
            heatmap *= passability.astype(np.float32)
        peak = float(heatmap.max())
        if peak > 1e-9:
            heatmap /= peak
        return heatmap, points

    @staticmethod
    def _add_rotated_gaussian(
        image: np.ndarray,
        cx: float,
        cy: float,
        sigma_major: float,
        sigma_minor: float,
        angle_deg: float,
        weight: float,
    ) -> None:
        h, w = image.shape[:2]
        radius = int(max(8.0, min(max(sigma_major, sigma_minor) * 3.0, max(h, w) * 0.55)))
        x0 = max(0, int(cx) - radius)
        x1 = min(w, int(cx) + radius + 1)
        y0 = max(0, int(cy) - radius)
        y1 = min(h, int(cy) + radius + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        dx = xx - cx
        dy = yy - cy
        theta = math.radians(angle_deg)
        ct, st = math.cos(theta), math.sin(theta)
        along = dx * ct + dy * st
        across = -dx * st + dy * ct
        gaussian = np.exp(
            -0.5
            * (
                (along / max(2.0, sigma_major)) ** 2
                + (across / max(2.0, sigma_minor)) ** 2
            )
        ).astype(np.float32)
        image[y0:y1, x0:x1] += gaussian * float(max(0.03, weight))

