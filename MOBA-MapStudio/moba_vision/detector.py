from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .config import AppConfig, project_root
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
    radius = float(data.get("radius_px", 12.0)) * max(scale_x, scale_y)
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
            if math.hypot(cx - ox, cy - oy) <= radius:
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

    def _team_mask(self, hsv: np.ndarray, team: str) -> np.ndarray:
        if team == "enemy":
            low_red = cv2.inRange(hsv, (0, 150, 135), (20, 255, 255))
            high_red = cv2.inRange(hsv, (160, 150, 135), (179, 255, 255))
            mask = cv2.bitwise_or(low_red, high_red)
        else:
            mask = cv2.inRange(hsv, (84, 140, 135), (126, 255, 255))
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        return mask

    def _detect_portrait_rings(self, image: np.ndarray) -> list[Detection]:
        """Find circular hero portraits whose low-resolution color masks fragment."""
        h, w = image.shape[:2]
        scale_x, scale_y = w / 362.0, h / 355.0
        scale = max(0.65, min(1.15, (scale_x + scale_y) / 2.0))
        gray = cv2.medianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 5)
        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=1.15,
            minDist=max(11, int(round(16 * scale))),
            param1=80,
            param2=23,
            minRadius=max(8, int(round(13 * scale))),
            maxRadius=max(16, int(round(25 * scale))),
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
            if self.static_exclusions:
                ref = self.static_exclusions["reference"]
                sx, sy = w / max(1.0, float(ref["width"])), h / max(1.0, float(ref["height"]))
                fixed = self.static_exclusions["objects"]
                if any(math.hypot(center_x - float(obj["x"]) * sx, center_y - float(obj["y"]) * sy) < 16 * scale for obj in fixed):
                    continue
                if any(
                    "tier" not in obj
                    and math.hypot(center_x - float(obj["x"]) * sx, center_y - float(obj["y"]) * sy) < 36 * scale
                    for obj in fixed
                ):
                    continue  # Neutral boss portraits are circular too.

            x0, x1 = max(0, center_x - radius), min(w, center_x + radius + 1)
            y0, y1 = max(0, center_y - radius), min(h, center_y + radius + 1)
            patch = hsv[y0:y1, x0:x1]
            yy, xx = np.ogrid[y0 - center_y:y1 - center_y, x0 - center_x:x1 - center_x]
            distance_sq = xx * xx + yy * yy
            annulus = (distance_sq <= radius * radius) & (distance_sq >= max(1, radius - 3) ** 2)
            ring = patch[annulus]
            ring = ring[ring[:, 1] >= 60]
            if ring.size == 0:
                continue
            hue = ring[:, 0]
            enemy_ratio = float(np.mean((hue <= 12) | (hue >= 168)))
            ally_ratio = float(np.mean((hue >= 45) & (hue <= 135)))
            # Skip broad ability/selection rings; hero portrait borders have a
            # stronger, more consistent team tint around the detected circle.
            if max(enemy_ratio, ally_ratio) < 0.70 or abs(enemy_ratio - ally_ratio) < 0.15:
                continue
            team = "enemy" if enemy_ratio > ally_ratio else "ally"
            score = max(enemy_ratio, ally_ratio)
            # A nearby overlapping portrait can pull the Hough center several
            # pixels away. Recenter on the visible team-colored outer ring.
            color = ((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 168)) if team == "enemy" else (
                (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 135)
            )
            saturation = hsv[:, :, 1] >= 60
            local_y, local_x = np.ogrid[:h, :w]
            delta_sq = (local_x - center_x) ** 2 + (local_y - center_y) ** 2
            annulus_color = color & saturation & (delta_sq >= max(1, radius - 4) ** 2) & (delta_sq <= (radius + 3) ** 2)
            points = cv2.findNonZero(annulus_color.astype(np.uint8))
            if points is not None and len(points) >= 10:
                bx, by, bw, bh = cv2.boundingRect(points)
                target_x, target_y = bx + bw / 2.0, by + bh / 2.0
                dx, dy = target_x - center_x, target_y - center_y
                shift = math.hypot(dx, dy)
                limit = radius * 0.45
                if shift > limit:
                    dx, dy = dx * limit / shift, dy * limit / shift
                center_x, center_y = int(round(center_x + dx)), int(round(center_y + dy))
            side = max(18.0 * scale, 2.0 * radius)
            candidates.append(
                Detection(
                    x1=max(0.0, center_x - side / 2),
                    y1=max(0.0, center_y - side / 2),
                    x2=min(float(w - 1), center_x + side / 2),
                    y2=min(float(h - 1), center_y + side / 2),
                    confidence=float(np.clip(0.60 + 0.39 * score, 0.0, 0.99)),
                    team=team,
                    label="敌方英雄" if team == "enemy" else "友方英雄",
                )
            )
        return candidates

    def detect(self, image: np.ndarray) -> list[Detection]:
        if image is None or image.size == 0:
            return []
        h, w = image.shape[:2]
        area_total = float(h * w)
        max_area = max(20.0, area_total * float(self.config.max_blob_area_frac))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        if bool(getattr(self.config, "adaptive_brightness", True)):
            mean_v = float(hsv[:, :, 2].mean())
            if mean_v < float(getattr(self.config, "brightness_threshold", 100.0)):
                hsv[:, :, 2] = self._clahe.apply(hsv[:, :, 2])
        detections: list[Detection] = []

        for team in ("enemy", "ally"):
            min_fraction = float(self.config.min_blob_area_frac)
            if team == "ally":
                min_fraction = float(getattr(self.config, "ally_min_blob_area_frac", min_fraction))
            min_area = max(26.0, area_total * min_fraction)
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
                if not (
                    int(getattr(self.config, "min_player_bbox_area", 170))
                    <= bbox_area
                    <= int(getattr(self.config, "max_player_bbox_area", 500))
                ):
                    continue
                aspect = bw / max(1.0, float(bh))
                # Towers are tall chess-piece shapes; minions are tiny dots.
                if aspect < 0.62 or aspect > 1.55:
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
                if ring_ratio < 0.05 or ring_score < 0.035:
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
                    )
                )

        portrait_rings = self._detect_portrait_rings(image)
        if portrait_rings:
            # When a clean portrait ring is available, prefer it over nearby
            # colored skill circles that satisfy the looser blob heuristic.
            detections = portrait_rings
        detections = self._nms(detections, 0.38)
        return _apply_static_exclusions(detections, image.shape, self.static_exclusions)

    @staticmethod
    def _nms(items: Iterable[Detection], threshold: float) -> list[Detection]:
        result: list[Detection] = []
        for detection in sorted(items, key=lambda d: d.confidence, reverse=True):
            if all(_iou(detection, kept) <= threshold for kept in result):
                result.append(detection)
        return sorted(result, key=lambda d: (d.team, d.x1, d.y1))


class YoloIconDetector:
    name = "YOLO 小目标模型"

    def __init__(self, model_path: Path, config: AppConfig):
        from ultralytics import YOLO  # Lazy import keeps the baseline app lightweight.

        self.model = YOLO(str(model_path))
        self.config = config
        self.static_exclusions = _load_static_exclusions()

    def _team_for(self, class_id: int, class_name: str) -> str:
        lowered = class_name.lower()
        if any(token in lowered for token in ("enemy", "red", "hostile", "敌方")):
            return "enemy"
        if any(token in lowered for token in ("self", "ego", "player", "自己", "本人")):
            return "self"
        if any(token in lowered for token in ("ally", "blue", "friendly", "友方")):
            return "ally"
        if any(token in lowered for token in ("enemy", "red", "hostile", "敌方")):
            return "enemy"
        return {0: "enemy", 1: "ally", 2: "self"}.get(class_id, "ally")

    def detect(self, image: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=image,
            conf=float(self.config.detector_conf),
            imgsz=640,
            verbose=False,
        )
        detections: list[Detection] = []
        if not results:
            return detections
        result = results[0]
        names = result.names or {}
        if result.boxes is None:
            return detections
        for box in result.boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            class_id = int(box.cls[0].detach().cpu().item())
            confidence = float(box.conf[0].detach().cpu().item())
            class_name = str(names.get(class_id, class_id))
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
                )
            )
        return _apply_static_exclusions(detections, image.shape, self.static_exclusions)


def create_detector(config: AppConfig, model_path: Path | None) -> ColorIconDetector | YoloIconDetector:
    if model_path and model_path.exists() and model_path.stat().st_size > 0:
        try:
            return YoloIconDetector(model_path, config)
        except Exception:
            pass
    return ColorIconDetector(config)

