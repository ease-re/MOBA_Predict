from __future__ import annotations

import json
import math
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .config import AppConfig, project_root
from .coordinates import MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH
from .hero_identity import hero_portraits
from .types import Detection


def _clip_box(x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> tuple[float, float, float, float]:
    return (
        max(0.0, min(float(w - 1), x1)),
        max(0.0, min(float(h - 1), y1)),
        max(0.0, min(float(w - 1), x2)),
        max(0.0, min(float(h - 1), y2)),
    )


def _iou(a: Detection, b: Detection) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def _prefer_largest_same_center(items: Iterable[Detection], threshold: float = 0.52) -> list[Detection]:
    """Collapse near-identical detections of different sizes, keeping the larger box.

    Spatial proximity is deliberately tight: two nearby heroes should remain
    separate unless their boxes are almost concentric and one substantially
    contains the other.
    """
    kept: list[Detection] = []
    for detection in sorted(
        items,
        key=lambda item: (item.width * item.height, item.confidence),
        reverse=True,
    ):
        cx, cy = detection.center
        duplicate = False
        for other in kept:
            if detection.team != other.team:
                continue
            ox, oy = other.center
            min_side = min(detection.width, detection.height, other.width, other.height)
            if math.hypot(cx - ox, cy - oy) > max(3.0, min_side * 0.24):
                continue
            ix1, iy1 = max(detection.x1, other.x1), max(detection.y1, other.y1)
            ix2, iy2 = min(detection.x2, other.x2), min(detection.y2, other.y2)
            intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            smaller_area = min(detection.width * detection.height, other.width * other.height)
            containment = intersection / max(1.0, smaller_area)
            if _iou(detection, other) >= threshold or containment >= 0.78:
                duplicate = True
                break
        if not duplicate:
            kept.append(detection)
    return sorted(kept, key=lambda item: (item.team, item.x1, item.y1))


def _load_static_exclusions() -> dict | None:
    path = project_root() / "assets" / "map_data" / "static_objects.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        coordinates = data.get("coordinate_system", {})
        return {
            "reference": {
                "width": coordinates.get("width", 362),
                "height": coordinates.get("height", 355),
            },
            "radius_px": 12.0,
            "objects": data.get("towers", []) + data.get("neutral_objectives", []),
        }
    except Exception:
        return None


def _apply_static_exclusions(
    detections: list[Detection],
    shape: tuple[int, ...],
    data: dict | None,
) -> list[Detection]:
    if not data or not detections:
        return detections
    h, w = shape[:2]
    reference = data.get("reference", {})
    ref_w = max(1.0, float(reference.get("width", w)))
    ref_h = max(1.0, float(reference.get("height", h)))
    scale_x, scale_y = w / ref_w, h / ref_h
    objects = data.get("objects", [])
    filtered: list[Detection] = []
    for detection in detections:
        cx, cy = detection.center
        suppressed = False
        for obj in objects:
            if obj.get("team") and obj.get("team") != detection.team:
                continue
            ox = float(obj.get("x", 0.0)) * scale_x
            oy = float(obj.get("y", 0.0)) * scale_y
            bbox = obj.get("bbox", [0.0, 0.0, 0.0, 0.0])
            object_w = float(obj.get("w", bbox[2] if len(bbox) > 2 else 0.0)) * scale_x
            object_h = float(obj.get("h", bbox[3] if len(bbox) > 3 else 0.0)) * scale_y
            half_w = max(8.0 * scale_x, object_w * 0.58 + 3.0 * scale_x)
            half_h = max(10.0 * scale_y, object_h * 0.58 + 3.0 * scale_y)
            if ((cx - ox) / half_w) ** 2 + ((cy - oy) / half_h) ** 2 <= 1.0:
                suppressed = True
                break
        if not suppressed:
            filtered.append(detection)
    return filtered


class ColorIconDetector:
    """Interpretable small-icon baseline based on team-colour rings and shapes.

    This is intentionally a baseline rather than a claim of final accuracy. When a
    fine-tuned YOLO model is present, ``create_detector`` uses it instead.
    """

    name = "颜色/形状基线"

    def __init__(self, config: AppConfig):
        self.config = config
        self.static_exclusions = _load_static_exclusions()
        self._clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.hero_portraits = hero_portraits()
        self.last_raw_candidates: list[Detection] = []

    def _team_mask(self, hsv: np.ndarray, team: str) -> np.ndarray:
        if team == "enemy":
            low_red = cv2.inRange(hsv, (0, 105, 85), (23, 255, 255))
            high_red = cv2.inRange(hsv, (155, 105, 85), (179, 255, 255))
            mask = cv2.bitwise_or(low_red, high_red)
        else:
            mask = cv2.inRange(hsv, (76, 85, 78), (136, 255, 255))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return mask

    @staticmethod
    def _near_static_object(
        center_x: float,
        center_y: float,
        image_w: int,
        image_h: int,
        objects: list[dict],
        ref_w: float,
        ref_h: float,
    ) -> bool:
        scale_x, scale_y = image_w / max(1.0, ref_w), image_h / max(1.0, ref_h)
        for obj in objects:
            ox = float(obj.get("x", 0.0)) * scale_x
            oy = float(obj.get("y", 0.0)) * scale_y
            bbox = obj.get("bbox", [0.0, 0.0, 0.0, 0.0])
            object_w = float(obj.get("w", bbox[2] if len(bbox) > 2 else 0.0)) * scale_x
            object_h = float(obj.get("h", bbox[3] if len(bbox) > 3 else 0.0)) * scale_y
            half_w = max(8.0 * scale_x, object_w * 0.58 + 3.0 * scale_x)
            half_h = max(10.0 * scale_y, object_h * 0.58 + 3.0 * scale_y)
            if ((center_x - ox) / half_w) ** 2 + ((center_y - oy) / half_h) ** 2 <= 1.0:
                return True
        return False

    @staticmethod
    def _fit_ring_center(
        color_mask: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
    ) -> tuple[float, float, float, float] | None:
        """Fit visible team-coloured arc pixels instead of using a loose bbox."""
        h, w = color_mask.shape[:2]
        pad = max(5, int(radius * 0.35))
        x0, x1 = max(0, center_x - radius - pad), min(w, center_x + radius + pad + 1)
        y0, y1 = max(0, center_y - radius - pad), min(h, center_y + radius + pad + 1)
        yy, xx = np.nonzero(color_mask[y0:y1, x0:x1])
        if len(xx) < 12:
            return None
        xx = xx.astype(np.float64) + x0
        yy = yy.astype(np.float64) + y0
        distance = np.hypot(xx - center_x, yy - center_y)
        keep = (distance >= max(2.0, radius - pad)) & (distance <= radius + pad)
        xx, yy = xx[keep], yy[keep]
        if len(xx) < 12:
            return None

        for _ in range(2):
            matrix = np.column_stack((2.0 * xx, 2.0 * yy, np.ones_like(xx)))
            target = xx * xx + yy * yy
            try:
                fitted = np.linalg.lstsq(matrix, target, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
            fit_x, fit_y = float(fitted[0]), float(fitted[1])
            radii = np.hypot(xx - fit_x, yy - fit_y)
            median_radius = float(np.median(radii))
            keep = np.abs(radii - median_radius) <= max(1.6, radius * 0.13)
            xx, yy = xx[keep], yy[keep]
            if len(xx) < 12:
                return None

        radii = np.hypot(xx - fit_x, yy - fit_y)
        fit_radius = float(np.median(radii))
        angles = np.mod(np.arctan2(yy - fit_y, xx - fit_x), 2.0 * np.pi)
        sectors = np.unique(np.floor(angles * 12.0 / (2.0 * np.pi)).astype(int)).size
        coverage = sectors / 12.0
        residual = float(np.median(np.abs(radii - fit_radius)))
        shift = math.hypot(fit_x - center_x, fit_y - center_y)
        # Accept a visible partial arc only when its fitted geometry is coherent.
        # This frame's pixels alone determine the result; no motion gate follows.
        if coverage < 0.25 or residual > max(1.8, radius * 0.16):
            return None
        if shift > radius * 0.38 or not (radius * 0.68 <= fit_radius <= radius * 1.32):
            return None
        quality = float(np.clip(coverage * (1.0 - residual / max(2.0, radius * 0.2)), 0.0, 1.0))
        return fit_x, fit_y, fit_radius, quality

    def _detect_portrait_rings(self, image: np.ndarray) -> list[Detection]:
        """Find circular hero portraits whose low-resolution color masks fragment."""
        h, w = image.shape[:2]
        scale_x, scale_y = w / 362.0, h / 355.0
        scale = max(0.65, min(1.15, (scale_x + scale_y) / 2.0))
        gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.1,
            # Allow two nearby portraits to survive Hough's own distance gate;
            # NMS below handles duplicate circles for the same marker.
            minDist=max(7, int(round(9 * scale))),
            param1=72,
            param2=17,
            minRadius=max(6, int(round(8 * scale))),
            maxRadius=max(18, int(round(30 * scale))),
        )
        if circles is None:
            return []

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        candidates: list[Detection] = []
        for center_x, center_y, radius in np.round(circles[0]).astype(int):
            if center_x < 18 * scale and center_y > 300 * scale:
                continue  # Player portrait outside the lower-left map edge.
            if center_x > 320 * scale and center_y > 300 * scale:
                continue  # Fixed circular map-frame ornament.
            x0, x1 = max(0, center_x - radius), min(w, center_x + radius + 1)
            y0, y1 = max(0, center_y - radius), min(h, center_y + radius + 1)
            patch = hsv[y0:y1, x0:x1]
            yy, xx = np.ogrid[y0 - center_y:y1 - center_y, x0 - center_x:x1 - center_x]
            distance_sq = xx * xx + yy * yy
            annulus = (distance_sq <= radius * radius) & (distance_sq >= max(1, radius - 3) ** 2)
            ring = patch[annulus]
            ring = ring[ring[:, 1] >= 80]
            if ring.size == 0:
                continue
            hue = ring[:, 0]
            enemy_ratio = float(np.mean((hue <= 25) | (hue >= 153)))
            ally_ratio = float(np.mean((hue >= 76) & (hue <= 136)))
            # Skip broad ability/selection rings; hero portrait borders have a
            # stronger, more consistent team tint around the detected circle.
            if max(enemy_ratio, ally_ratio) < 0.50 or abs(enemy_ratio - ally_ratio) < 0.10:
                continue
            team = "enemy" if enemy_ratio > ally_ratio else "ally"
            score = max(enemy_ratio, ally_ratio)
            # A nearby overlapping portrait can pull the Hough center several
            # pixels away. Recenter on the visible team-colored outer ring.
            color = ((hsv[:, :, 0] <= 25) | (hsv[:, :, 0] >= 153)) if team == "enemy" else (
                (hsv[:, :, 0] >= 76) & (hsv[:, :, 0] <= 136)
            )
            color_mask = color & (hsv[:, :, 1] >= 85)
            fitted = self._fit_ring_center(color_mask.astype(np.uint8), center_x, center_y, radius)
            if fitted is None:
                continue
            center_x_f, center_y_f, fitted_radius, fit_quality = fitted
            center_x, center_y = int(round(center_x_f)), int(round(center_y_f))
            radius = max(7, int(round(fitted_radius)))
            side = max(18.0 * scale, 2.0 * radius)
            if bool(getattr(self.config, "identify_hero_names", False)):
                hero_id, hero_name, identity_score = self.hero_portraits.identify_circle(
                    image,
                    int(center_x),
                    int(center_y),
                    int(radius),
                )
            else:
                hero_id, hero_name, identity_score = None, None, 0.0
            recall_score = self._recall_ring_score(hsv, center_x, center_y, radius)
            candidates.append(
                Detection(
                    x1=max(0.0, center_x - side / 2),
                    y1=max(0.0, center_y - side / 2),
                    x2=min(float(w - 1), center_x + side / 2),
                    y2=min(float(h - 1), center_y + side / 2),
                    confidence=float(np.clip(0.52 + 0.32 * score + 0.15 * fit_quality, 0.0, 0.99)),
                    team=team,
                    label="敌方英雄" if team == "enemy" else "友方英雄",
                    hero_id=hero_id,
                    hero_name=hero_name,
                    identity_score=identity_score,
                    recall_score=recall_score,
                    source="circle",
                )
            )
        return candidates

    @staticmethod
    def _recall_ring_score(hsv: np.ndarray, center_x: int, center_y: int, radius: int) -> float:
        """Score the bright warm annulus used by the minimap's recall effect."""
        h, w = hsv.shape[:2]
        outer_radius = max(radius + 4, int(round(radius * 2.15)))
        x0, x1 = max(0, center_x - outer_radius), min(w, center_x + outer_radius + 1)
        y0, y1 = max(0, center_y - outer_radius), min(h, center_y + outer_radius + 1)
        patch = hsv[y0:y1, x0:x1]
        if patch.size == 0:
            return 0.0
        yy, xx = np.ogrid[y0 - center_y:y1 - center_y, x0 - center_x:x1 - center_x]
        distance = np.hypot(xx, yy)
        annulus = (distance >= radius * 1.22) & (distance <= outer_radius)
        warm_yellow = (
            (patch[:, :, 0] >= 12)
            & (patch[:, :, 0] <= 43)
            & (patch[:, :, 1] >= 85)
            & (patch[:, :, 2] >= 170)
        )
        warm_white = (patch[:, :, 1] <= 95) & (patch[:, :, 2] >= 238)
        # The recall pulse may render warm gold or cool white/blue depending
        # on the game effect and capture color grading. Require broad angular
        # coverage below so isolated map lights do not count as a ring.
        bright_chromatic = (patch[:, :, 1] >= 125) & (patch[:, :, 2] >= 228)
        glow = warm_yellow | warm_white | bright_chromatic
        ys, xs = np.nonzero(annulus & glow)
        if len(xs) < max(12, int(radius * 2.5)):
            return 0.0
        angles = np.mod(np.arctan2(ys + y0 - center_y, xs + x0 - center_x), 2.0 * np.pi)
        sectors = np.unique(np.floor(angles * 24.0 / (2.0 * np.pi)).astype(int)).size
        return float(sectors / 24.0)

    def detect(self, image: np.ndarray) -> list[Detection]:
        if image is None or image.size == 0:
            self.last_raw_candidates = []
            return []
        source_h, source_w = image.shape[:2]
        # The embedded feed can be much smaller than the source screenshots
        # used to tune the detector. Normalize to the map's native coordinate
        # grid before looking for tiny team rings and then map boxes back.
        if (source_w, source_h) != (MAP_REFERENCE_WIDTH, MAP_REFERENCE_HEIGHT):
            image = cv2.resize(
                image,
                (MAP_REFERENCE_WIDTH, MAP_REFERENCE_HEIGHT),
                interpolation=cv2.INTER_NEAREST,
            )
        h, w = image.shape[:2]
        area_total = float(h * w)
        max_area = max(100.0, area_total * 0.020)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if bool(getattr(self.config, "adaptive_brightness", True)):
            mean_v = float(hsv[:, :, 2].mean())
            if mean_v < float(getattr(self.config, "brightness_threshold", 100.0)):
                hsv[:, :, 2] = self._clahe.apply(hsv[:, :, 2])
        detections: list[Detection] = []

        for team in ("enemy", "ally"):
            min_area = max(12.0, area_total * 0.00010)
            mask = self._team_mask(hsv, team)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = float(cv2.contourArea(contour))
                if area < min_area or area > max_area:
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                if bw < 5 or bh < 5:
                    continue
                if bw > w * 0.22 or bh > h * 0.22:
                    continue
                bbox_area = bw * bh
                if not (64 <= bbox_area <= 2600 and 7 <= bw <= 58 and 7 <= bh <= 58):
                    continue
                aspect = bw / max(1.0, float(bh))
                # Towers are tall chess-piece shapes; minions are tiny dots.
                if aspect < 0.50 or aspect > 2.0:
                    continue
                perimeter = float(cv2.arcLength(contour, True))
                circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter > 0 else 0.0
                extent = area / max(1.0, float(bw * bh))
                if circularity < 0.22 and extent < 0.45:
                    continue
                patch = mask[y:y + bh, x:x + bw]
                yy, xx = np.ogrid[:bh, :bw]
                radius = max(2.0, min(bw, bh) * 0.50)
                outer = (xx - bw * 0.5) ** 2 + (yy - bh * 0.5) ** 2 <= radius ** 2
                inner_radius = radius * 0.56
                inner = (xx - bw * 0.5) ** 2 + (yy - bh * 0.5) ** 2 <= inner_radius ** 2
                ring = outer & ~inner
                ring_ratio = float(patch[ring].mean() / 255.0) if ring.any() else 0.0
                center_ratio = float(patch[inner].mean() / 255.0) if inner.any() else 0.0
                ring_score = ring_ratio * (1.0 - 0.65 * center_ratio)
                if ring_ratio < 0.035 or ring_score < 0.022:
                    continue
                shape_score = 0.44 * min(1.0, circularity) + 0.28 * min(1.0, extent) + 0.28 * min(1.0, ring_score)
                confidence = float(np.clip(0.50 + 0.50 * shape_score, 0.0, 0.99))
                if confidence < float(self.config.detector_conf):
                    continue
                cx, cy = x + bw * 0.5, y + bh * 0.5
                side = max(10.0, float(max(bw, bh)))
                x1, y1, x2, y2 = _clip_box(cx - side * 0.5, cy - side * 0.5, cx + side * 0.5, cy + side * 0.5, w, h)
                detections.append(
                    Detection(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        confidence=confidence,
                        team=team,
                        label="敌方英雄" if team == "enemy" else "友方英雄",
                        source="color_blob",
                    )
                )

        portrait_rings = self._detect_portrait_rings(image)
        # Hough circles have high precision but can miss tiny/fragmented rings.
        # Merge them with the lower-level color/shape candidates so one good
        # circle never suppresses every other hero in the same minimap.
        blob_detections = _apply_static_exclusions(detections, image.shape, self.static_exclusions)
        # Hero icons can overlap during a fight. A stricter overlap threshold
        # avoids merging two nearby same-team heroes into a single detection.
        raw_candidates = portrait_rings + blob_detections
        merged = self._nms(raw_candidates, 0.52)
        scale_x, scale_y = source_w / MAP_REFERENCE_WIDTH, source_h / MAP_REFERENCE_HEIGHT
        def to_source(item: Detection) -> Detection:
            return replace(
                item,
                x1=item.x1 * scale_x,
                y1=item.y1 * scale_y,
                x2=item.x2 * scale_x,
                y2=item.y2 * scale_y,
            )
        self.last_raw_candidates = [to_source(item) for item in merged]
        return [to_source(item) for item in merged]

    @staticmethod
    def _nms(items: Iterable[Detection], threshold: float) -> list[Detection]:
        return _prefer_largest_same_center(items, threshold)


class YoloIconDetector:
    name = "YOLO 当前帧检测"

    def __init__(self, model_path: Path, config: AppConfig):
        from ultralytics import YOLO  # Lazy import keeps the baseline app lightweight.

        self.model = YOLO(str(model_path))
        self.config = config
        self.last_raw_candidates: list[Detection] = []

    def _team_for(self, class_id: int, class_name: str) -> str:
        lowered = class_name.lower()
        if any(token in lowered for token in ("enemy", "red", "hostile", "敌方")):
            return "enemy"
        if any(token in lowered for token in ("self", "ego", "player", "自己", "本人")):
            return "self"
        if any(token in lowered for token in ("ally", "blue", "friendly", "友方")):
            return "ally"
        return {0: "enemy", 1: "ally", 2: "self"}.get(class_id, "ally")

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image,
            conf=float(getattr(self.config, "yolo_conf", 0.05)),
            imgsz=int(getattr(self.config, "yolo_imgsz", 960)),
            iou=0.7,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            self.last_raw_candidates = []
            return detections
        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            self.last_raw_candidates = []
            return detections
        for box in result.boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            class_id = int(box.cls[0].detach().cpu().item())
            confidence = float(box.conf[0].detach().cpu().item())
            if hasattr(names, "get"):
                class_name = str(names.get(class_id, class_id))
            else:
                class_name = str(names[class_id]) if class_id < len(names) else str(class_id)
            team = self._team_for(class_id, class_name)
            h, w = image.shape[:2]
            x1, y1, x2, y2 = _clip_box(*xyxy, w, h)
            detections.append(
                Detection(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=confidence,
                    team=team,
                    label=class_name,
                    source="yolo",
                )
            )
        detections = _prefer_largest_same_center(detections, 0.52)
        self.last_raw_candidates = list(detections)
        return detections


def create_detector(config: AppConfig, model_path: Path | None) -> ColorIconDetector | YoloIconDetector:
    if model_path and model_path.exists() and model_path.stat().st_size > 0:
        try:
            return YoloIconDetector(model_path, config)
        except Exception as exc:
            warnings.warn(
                f"Unable to load YOLO model at {model_path}; using the color-shape baseline: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            fallback = ColorIconDetector(config)
            fallback.name = "颜色/形状基线（YOLO模型加载失败）"
            return fallback
    fallback = ColorIconDetector(config)
    fallback.name = "颜色/形状基线（等待训练模型）"
    return fallback

