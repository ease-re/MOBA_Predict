from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path
import warnings

import cv2
import numpy as np

from .config import AppConfig, project_root
from .coordinates import MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH, reference_scales
from .detector import ColorIconDetector, YoloIconDetector, create_detector
from .dynamic_detector import DynamicBlobDetector
from .hero_consensus import ShortWindowHeroConsensus
from .map_prior import MapPrior
from .semantic_renderer import SemanticMapRenderer
from .renderer import draw_candidate_diagnostics, draw_minimap, draw_source
from .types import AnalysisFrame, Detection

MAX_HEROES_PER_TEAM = 5


def roi_pixels(shape: tuple[int, int], roi: list[float]) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x = int(round(float(roi[0]) * w))
    y = int(round(float(roi[1]) * h))
    rw = int(round(float(roi[2]) * w))
    rh = int(round(float(roi[3]) * h))
    x = max(0, min(w - 2, x))
    y = max(0, min(h - 2, y))
    rw = max(2, min(w - x, rw))
    rh = max(2, min(h - y, rh))
    return x, y, rw, rh


def limit_current_hero_detections(detections: list[Detection]) -> list[Detection]:
    """Keep at most five current-frame observations for each side, with no memory."""
    enemies = [item for item in detections if item.team == "enemy"]
    allies = [item for item in detections if item.team in {"ally", "self"}]
    selected = sorted(enemies, key=lambda item: item.confidence, reverse=True)[:MAX_HEROES_PER_TEAM]

    # If the model exposes a separate self class, count it within the five allies.
    self_candidates = [item for item in allies if item.team == "self"]
    ally_candidates = [item for item in allies if item.team != "self"]
    if self_candidates:
        selected.append(max(self_candidates, key=lambda item: item.confidence))
        selected.extend(sorted(ally_candidates, key=lambda item: item.confidence, reverse=True)[:MAX_HEROES_PER_TEAM - 1])
    else:
        selected.extend(sorted(ally_candidates, key=lambda item: item.confidence, reverse=True)[:MAX_HEROES_PER_TEAM])
    return sorted(selected, key=lambda item: (item.team == "enemy", item.center[1], item.center[0]))


class AnalysisEngine:
    def __init__(self, config: AppConfig, model_path: Path | None = None):
        self.config = config
        self.model_path = model_path or (project_root() / "models" / "moba_minimap.pt")
        self.detector = create_detector(config, self.model_path)
        self.hero_consensus = ShortWindowHeroConsensus()
        self.map_prior = MapPrior()
        self.dynamic_detector = DynamicBlobDetector(config)
        self.semantic_renderer = SemanticMapRenderer()
        self._last_process = 0.0
        self._fps_ema = 0.0
        self._next_map_locate_at = 0.0

    def process(self, frame: np.ndarray, frame_index: int, now: float) -> AnalysisFrame:
        started = time.perf_counter()
        x, y, rw, rh = roi_pixels(frame.shape[:2], self.config.roi)
        minimap = frame[y:y + rh, x:x + rw].copy()
        if minimap.size == 0:
            raise ValueError("小地图 ROI 超出画面范围，请重新框选。")

        self.map_prior.resize_to((rh, rw))
        map_visible, map_correlation = self.map_prior.visibility(minimap)
        locate_now = time.monotonic()
        if not map_visible and locate_now >= self._next_map_locate_at:
            self._next_map_locate_at = locate_now + 0.35
            located, match_score = self.map_prior.locate(frame)
            if located is not None:
                x, y, rw, rh = located
                minimap = frame[y:y + rh, x:x + rw].copy()
                self.config.roi = [x / frame.shape[1], y / frame.shape[0], rw / frame.shape[1], rh / frame.shape[0]]
                self.map_prior.resize_to((rh, rw))
                map_visible, map_correlation = self.map_prior.visibility(minimap)
                map_correlation = max(map_correlation, match_score if map_visible else map_correlation)
        detection_started = time.perf_counter()
        detections: list[Detection] = []
        raw_candidates: list[Detection] = []
        if map_visible:
            try:
                detected = self.detector.detect(minimap)
                raw_candidates = list(getattr(self.detector, "last_raw_candidates", detected))
                detections = limit_current_hero_detections(detected)
            except Exception as exc:
                if not isinstance(self.detector, YoloIconDetector):
                    raise
                warnings.warn(
                    f"YOLO frame detection failed; switching to the color-shape baseline: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                fallback = ColorIconDetector(self.config)
                fallback.name = "颜色/形状基线（YOLO运行失败）"
                self.detector = fallback
                detected = self.detector.detect(minimap)
                raw_candidates = list(getattr(self.detector, "last_raw_candidates", detected))
                detections = limit_current_hero_detections(detected)
        detection_ms = (time.perf_counter() - detection_started) * 1000.0
        scale_x, scale_y = reference_scales(rw, rh)
        reference_detections = [
            replace(
                detection,
                x1=detection.x1 * scale_x,
                y1=detection.y1 * scale_y,
                x2=detection.x2 * scale_x,
                y2=detection.y2 * scale_y,
            )
            for detection in detections
        ]
        debug_candidates = sorted(
            sorted(raw_candidates, key=lambda item: item.confidence, reverse=True)[:40],
            key=lambda item: (item.team == "enemy", item.center[1], item.center[0], item.source),
        )
        reference_debug_candidates = [
            replace(
                detection,
                x1=detection.x1 * scale_x,
                y1=detection.y1 * scale_y,
                x2=detection.x2 * scale_x,
                y2=detection.y2 * scale_y,
            )
            for detection in debug_candidates
        ]
        if map_visible:
            canonical_minimap = cv2.resize(
                minimap,
                (MAP_REFERENCE_WIDTH, MAP_REFERENCE_HEIGHT),
                interpolation=cv2.INTER_LINEAR,
            )
            track_views = self.hero_consensus.update(reference_detections, canonical_minimap, now)
        else:
            self.hero_consensus.reset()
            track_views = []
        dynamic = (
            self.dynamic_detector.detect(
                minimap,
                hero_centers=[detection.center for detection in reference_detections],
                observed_centers=[detection.center for detection in reference_detections],
                now=now,
            )
            if map_visible
            else DynamicBlobDetector._empty()
        )
        heatmap = np.zeros((MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH), dtype=np.float32)
        predictions = []

        elapsed = time.perf_counter() - started
        instantaneous_fps = 1.0 / max(1e-6, elapsed)
        self._fps_ema = instantaneous_fps if self._fps_ema <= 0 else 0.86 * self._fps_ema + 0.14 * instantaneous_fps
        metrics = {
            "fps": self._fps_ema,
            "detection_ms": detection_ms,
            "latency_ms": elapsed * 1000.0,
            "detections": len(detections),
            "raw_candidates": len(raw_candidates),
            "debug_candidates": len(debug_candidates),
            "tracks": len(track_views),
            "model": self.detector.name,
            "horizon": float(self.config.horizon),
            "map_visible": bool(map_visible),
            "map_correlation": float(map_correlation),
            "minions": len(dynamic["enemy_minions"]) + len(dynamic["ally_minions"]),
            "jungle_monsters": len(dynamic["jungle_monsters"]),
            "buffs": len(dynamic["buffs"]),
        }
        source_view = draw_source(frame, (x, y, rw, rh) if map_visible else None, detections, metrics)
        minimap_view = draw_minimap(minimap, track_views, detections, map_visible=map_visible)
        candidate_view = draw_candidate_diagnostics(
            minimap,
            debug_candidates,
            total_count=len(raw_candidates),
            map_visible=map_visible,
        )
        if now < 10000:
            time_label = f"{int(now // 60):02d}:{int(now % 60):02d}"
        else:
            time_label = time.strftime("%H:%M:%S")
        semantic_image = self.semantic_renderer.render(
            track_views,
            dynamic=dynamic,
            label=time_label,
            map_visible=map_visible,
            assignment_time=time_label,
        )
        tactical_view = cv2.cvtColor(np.asarray(semantic_image), cv2.COLOR_RGB2BGR)
        return AnalysisFrame(
            frame_index=frame_index,
            timestamp=now,
            source_frame=source_view,
            minimap=minimap,
            annotated_minimap=minimap_view,
            tactical_view=tactical_view,
            detections=detections,
            tracks=track_views,
            predictions=predictions,
            heatmap=heatmap,
            metrics=metrics,
            roi_px=(x, y, rw, rh),
            dynamic_objects=dynamic,
            raw_candidates=reference_debug_candidates,
            candidate_view=candidate_view,
        )

    def reset(self) -> None:
        self.hero_consensus.reset()
        self.dynamic_detector = DynamicBlobDetector(self.config)
        self._next_map_locate_at = 0.0


class SessionLogger:
    def __init__(self, config: AppConfig, enabled: bool = True):
        self.enabled = enabled
        self.base_dir: Path | None = None
        self.file = None
        self.writer = None
        if not enabled:
            return
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.base_dir = project_root() / "logs" / stamp
        self.base_dir.mkdir(parents=True, exist_ok=True)
        (self.base_dir / "config.json").write_text(
            json.dumps(config.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.file = (self.base_dir / "observations.csv").open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            [
                "frame",
                "time",
                "observation_index",
                "object_type",
                "team",
                "x",
                "y",
                "confidence",
                "label",
            ]
        )
        self._frame_counter = 0

    def log(self, analysis: AnalysisFrame) -> None:
        if not self.enabled or self.writer is None:
            return
        self._frame_counter += 1
        for index, track in enumerate(analysis.tracks, 1):
            self.writer.writerow(
                [
                    analysis.frame_index,
                    f"{analysis.timestamp:.4f}",
                    index,
                    "hero",
                    track.team,
                    f"{track.x:.2f}",
                    f"{track.y:.2f}",
                    f"{track.confidence:.3f}",
                    track.hero_name or "",
                ]
            )
        for group, objects in analysis.dynamic_objects.items():
            for index, item in enumerate(objects, 1):
                self.writer.writerow([
                    analysis.frame_index,
                    f"{analysis.timestamp:.4f}",
                    index,
                    group,
                    "neutral" if group in {"jungle_monsters", "buffs"} else group,
                    f"{item['x']:.2f}",
                    f"{item['y']:.2f}",
                    f"{item.get('score', 0):.3f}",
                    item.get("label", f"{group}_{index}"),
                ])

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
            self.writer = None

