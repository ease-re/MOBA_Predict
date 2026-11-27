from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig, project_root
from .detector import create_detector
from .dynamic_detector import DynamicBlobDetector
from .map_prior import MapPrior
from .predictor import ProbabilityPredictor
from .semantic_renderer import SemanticMapRenderer
from .renderer import draw_minimap, draw_source, draw_tactical
from .tracker import MultiObjectTracker
from .types import AnalysisFrame, Detection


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


class AnalysisEngine:
    def __init__(self, config: AppConfig, model_path: Path | None = None):
        self.config = config
        self.model_path = model_path or (project_root() / "models" / "moba_minimap.pt")
        self.detector = create_detector(config, self.model_path)
        self.tracker = MultiObjectTracker(config)
        self.predictor = ProbabilityPredictor(config)
        self.map_prior = MapPrior()
        self.dynamic_detector = DynamicBlobDetector(config)
        self.semantic_renderer = SemanticMapRenderer()
        self.hero_sprite_cache: dict[int, np.ndarray] = {}
        self._last_process = 0.0
        self._fps_ema = 0.0

    def process(self, frame: np.ndarray, frame_index: int, now: float) -> AnalysisFrame:
        started = time.perf_counter()
        x, y, rw, rh = roi_pixels(frame.shape[:2], self.config.roi)
        minimap = frame[y:y + rh, x:x + rw].copy()
        if minimap.size == 0:
            raise ValueError("小地图 ROI 超出画面范围，请重新框选。")

        self.map_prior.resize_to((rh, rw))
        map_visible, map_correlation = self.map_prior.visibility(minimap)
        if not map_visible:
            located, match_score = self.map_prior.locate(frame)
            if located is not None:
                x, y, rw, rh = located
                minimap = frame[y:y + rh, x:x + rw].copy()
                self.config.roi = [x / frame.shape[1], y / frame.shape[0], rw / frame.shape[1], rh / frame.shape[0]]
                self.map_prior.resize_to((rh, rw))
                map_visible, map_correlation = self.map_prior.visibility(minimap)
                map_correlation = max(map_correlation, match_score if map_visible else map_correlation)
        _, wall_mask = self.map_prior.resize_to((rh, rw))
        detection_started = time.perf_counter()
        detections: list[Detection] = self.detector.detect(minimap) if map_visible else []
        detection_ms = (time.perf_counter() - detection_started) * 1000.0
        if map_visible:
            tracks = self.tracker.update(detections, now=now, bounds=(rw, rh))
        else:
            # A missing minimap is a hard boundary between observations. Clear
            # tracks and crops immediately so menus/loading screens cannot leave
            # stale coordinates or hero portraits in the UI.
            self.tracker.reset()
            self.hero_sprite_cache.clear()
            tracks = []
        track_views = [track.as_view(now) for track in tracks]
        dynamic = (
            self.dynamic_detector.detect(minimap, [(track.x, track.y) for track in track_views])
            if map_visible
            else DynamicBlobDetector._empty()
        )
        hero_sprites = self._capture_hero_sprites(minimap, detections, track_views) if map_visible else {}
        passability = MapPrior.passability(wall_mask, (rh, rw))
        heatmap, predictions = self.predictor.predict(
            tracks,
            shape=(rh, rw),
            horizon_s=float(self.config.horizon),
            now=now,
            passability=passability,
        )

        elapsed = time.perf_counter() - started
        instantaneous_fps = 1.0 / max(1e-6, elapsed)
        self._fps_ema = instantaneous_fps if self._fps_ema <= 0 else 0.86 * self._fps_ema + 0.14 * instantaneous_fps
        metrics = {
            "fps": self._fps_ema,
            "detection_ms": detection_ms,
            "latency_ms": elapsed * 1000.0,
            "detections": len(detections),
            "tracks": len(tracks),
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
            hero_sprites=hero_sprites,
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
        )

    def _capture_hero_sprites(self, minimap: np.ndarray, detections: list[Detection], tracks: list) -> dict[int, np.ndarray]:
        height, width = minimap.shape[:2]
        active_ids = {track.track_id for track in tracks}
        self.hero_sprite_cache = {key: value for key, value in self.hero_sprite_cache.items() if key in active_ids}
        for track in tracks:
            candidates = [item for item in detections if item.team == track.team]
            if not candidates:
                continue
            detection = min(candidates, key=lambda item: (item.center[0] - track.x) ** 2 + (item.center[1] - track.y) ** 2)
            if np.hypot(detection.center[0] - track.x, detection.center[1] - track.y) > 22:
                continue
            diameter = max(8, int(round(max(detection.width, detection.height) * 1.05)))
            cx, cy = map(int, detection.center)
            x0, y0 = max(0, cx - diameter // 2), max(0, cy - diameter // 2)
            x1, y1 = min(width, cx + diameter // 2 + 1), min(height, cy + diameter // 2 + 1)
            crop = minimap[y0:y1, x0:x1]
            if crop.size:
                self.hero_sprite_cache[track.track_id] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return dict(self.hero_sprite_cache)

    def reset(self) -> None:
        self.tracker.reset()
        self.hero_sprite_cache.clear()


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
        self.file = (self.base_dir / "tracks.csv").open("w", newline="", encoding="utf-8-sig")
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            [
                "frame",
                "time",
                "track_id",
                "object_type",
                "team",
                "x",
                "y",
                "vx",
                "vy",
                "confidence",
                "missing_s",
                "pred_x",
                "pred_y",
                "sigma_major",
                "sigma_minor",
                "horizon_s",
            ]
        )
        self._frame_counter = 0

    def log(self, analysis: AnalysisFrame) -> None:
        if not self.enabled or self.writer is None:
            return
        self._frame_counter += 1
        prediction_by_id = {prediction.track_id: prediction for prediction in analysis.predictions}
        for track in analysis.tracks:
            prediction = prediction_by_id.get(track.track_id)
            self.writer.writerow(
                [
                    analysis.frame_index,
                    f"{analysis.timestamp:.4f}",
                    track.track_id,
                    "hero",
                    track.team,
                    f"{track.x:.2f}",
                    f"{track.y:.2f}",
                    f"{track.vx:.2f}",
                    f"{track.vy:.2f}",
                    f"{track.confidence:.3f}",
                    f"{track.missing_s:.3f}",
                    f"{prediction.x:.2f}" if prediction else "",
                    f"{prediction.y:.2f}" if prediction else "",
                    f"{prediction.sigma_major:.2f}" if prediction else "",
                    f"{prediction.sigma_minor:.2f}" if prediction else "",
                    f"{analysis.metrics.get('horizon', 0.0):.2f}",
                ]
            )
        for group, objects in analysis.dynamic_objects.items():
            for index, item in enumerate(objects, 1):
                self.writer.writerow([
                    analysis.frame_index,
                    f"{analysis.timestamp:.4f}",
                    item.get("label", f"{group}_{index}"),
                    group,
                    "neutral" if group in {"jungle_monsters", "buffs"} else group,
                    f"{item['x']:.2f}",
                    f"{item['y']:.2f}",
                    "", "", f"{item.get('score', 0):.3f}", "", "", "", "", "",
                    f"{analysis.metrics.get('horizon', 0.0):.2f}",
                ])

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None
            self.writer = None

