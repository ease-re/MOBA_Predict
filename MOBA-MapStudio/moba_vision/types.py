from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    team: str
    label: str = "hero"
    hero_id: int | None = None
    hero_name: str | None = None
    identity_score: float = 0.0
    recall_score: float = 0.0
    detector_track_id: int | None = None
    source: str = "unknown"

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    def as_dict(self) -> dict[str, Any]:
        return {
            "x1": round(self.x1, 2),
            "y1": round(self.y1, 2),
            "x2": round(self.x2, 2),
            "y2": round(self.y2, 2),
            "confidence": round(self.confidence, 3),
            "team": self.team,
            "label": self.label,
            "hero_id": self.hero_id,
            "hero_name": self.hero_name,
            "identity_score": round(self.identity_score, 3),
            "recall_score": round(self.recall_score, 3),
            "detector_track_id": self.detector_track_id,
            "source": self.source,
        }


@dataclass
class TrackView:
    track_id: int
    team: str
    x: float
    y: float
    vx: float
    vy: float
    confidence: float
    missing_s: float
    trail: list[tuple[float, float]] = field(default_factory=list)
    hero_id: int | None = None
    hero_name: str | None = None
    state: str = "visible"
    is_recalling: bool = False


@dataclass
class PredictionPoint:
    track_id: int
    team: str
    x: float
    y: float
    sigma_major: float
    sigma_minor: float
    angle_deg: float
    confidence: float


@dataclass
class AnalysisFrame:
    frame_index: int
    timestamp: float
    source_frame: np.ndarray
    minimap: np.ndarray
    annotated_minimap: np.ndarray
    tactical_view: np.ndarray
    detections: list[Detection]
    tracks: list[TrackView]
    predictions: list[PredictionPoint]
    heatmap: np.ndarray
    metrics: dict[str, Any]
    roi_px: tuple[int, int, int, int]
    dynamic_objects: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    raw_candidates: list[Detection] = field(default_factory=list)
    candidate_view: np.ndarray | None = None

    def export_heatmap(self) -> np.ndarray:
        if self.heatmap.size == 0:
            return np.zeros((1, 1), dtype=np.float32)
        heat = self.heatmap.astype(np.float32)
        peak = float(heat.max())
        return heat / peak if peak > 1e-9 else heat

