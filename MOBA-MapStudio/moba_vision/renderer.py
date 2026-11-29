from __future__ import annotations

import math

import cv2
import numpy as np

from .coordinates import MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH
from .types import Detection, PredictionPoint, TrackView

BG = (14, 18, 27)
PANEL = (26, 33, 47)
WHITE = (238, 243, 250)
MUTED = (150, 164, 184)
CYAN = (255, 205, 60)
RED = (92, 92, 255)
BLUE = (255, 178, 72)


def _team_color(team: str) -> tuple[int, int, int]:
    if team == "enemy":
        return RED
    return BLUE


def _put(img: np.ndarray, text: str, xy: tuple[int, int], scale: float = 0.48, color=WHITE, thickness: int = 1) -> None:
    cv2.putText(img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _corner_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, length: int = 18, thickness: int = 2) -> None:
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness, cv2.LINE_AA)


def draw_source(
    frame: np.ndarray,
    roi_px: tuple[int, int, int, int] | None,
    detections: list[Detection],
    metrics: dict,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), (7, 10, 16), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    _put(out, "PLAYER-SCREEN INPUT", (18, 33), 0.59, WHITE, 1)
    _put(out, "LOCAL PIXELS / NO GAME MEMORY", (max(18, w - 350), 33), 0.48, CYAN, 1)

    if roi_px is not None:
        x, y, rw, rh = roi_px
        tint = out.copy()
        cv2.rectangle(tint, (0, 0), (w, h), (8, 12, 20), -1)
        cv2.rectangle(tint, (x, y), (x + rw, y + rh), (255, 255, 255), -1)
        out = cv2.addWeighted(tint, 0.12, out, 0.88, 0, out)
        _corner_rect(out, x, y, x + rw, y + rh, CYAN, 20, 2)
        _put(out, "MINIMAP ROI", (x, max(68, y - 9)), 0.45, CYAN, 1)
        for detection in detections:
            cx, cy = detection.center
            gx, gy = int(x + cx), int(y + cy)
            cv2.circle(out, (gx, gy), 3, _team_color(detection.team), -1, cv2.LINE_AA)

    fps = metrics.get("fps", 0.0)
    latency = metrics.get("latency_ms", 0.0)
    _put(out, f"FPS {fps:04.1f}   LATENCY {latency:05.1f} ms", (18, h - 18), 0.48, WHITE, 1)
    if not bool(metrics.get("map_visible", True)):
        _put(out, "WAITING FOR MINIMAP", (max(18, w - 330), h - 18), 0.46, RED, 1)
    return out


def draw_minimap(
    minimap: np.ndarray,
    tracks: list[TrackView],
    detections: list[Detection],
    width: int = 480,
    map_visible: bool = True,
) -> np.ndarray:
    h, w = minimap.shape[:2]
    scale = width / max(1, w)
    resized = cv2.resize(minimap, (width, max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    out = resized.copy()
    dark = (out.astype(np.float32) * 0.78).astype(np.uint8)
    out = dark
    for detection in detections:
        x1 = int(detection.x1 * scale)
        y1 = int(detection.y1 * scale)
        x2 = int(detection.x2 * scale)
        y2 = int(detection.y2 * scale)
        color = _team_color(detection.team)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    for track in tracks:
        native_x = track.x * w / MAP_REFERENCE_WIDTH
        native_y = track.y * h / MAP_REFERENCE_HEIGHT
        cx, cy = int(native_x * scale), int(native_y * scale)
        color = _team_color(track.team)
        cv2.circle(out, (cx, cy), 8, color, 2, cv2.LINE_AA)

    banner = out.copy()
    cv2.rectangle(banner, (0, 0), (out.shape[1], 34), (8, 11, 17), -1)
    out = cv2.addWeighted(banner, 0.76, out, 0.24, 0)
    _put(out, "MINIMAP PERCEPTION", (12, 23), 0.48, WHITE, 1)
    _put(out, f"{len(tracks)} HEROES", (out.shape[1] - 108, 23), 0.42, MUTED, 1)
    if not map_visible:
        veil = out.copy()
        cv2.rectangle(veil, (0, 34), (out.shape[1], out.shape[0]), (8, 10, 16), -1)
        out = cv2.addWeighted(veil, 0.62, out, 0.38, 0)
        _put(out, "MAP OCCLUDED", (out.shape[1] // 2 - 72, out.shape[0] // 2), 0.56, RED, 1)
    return out


def draw_candidate_diagnostics(
    minimap: np.ndarray,
    candidates: list[Detection],
    total_count: int,
    width: int = 480,
    map_visible: bool = True,
) -> np.ndarray:
    """Show numbered detector proposals before team caps and track association."""
    h, w = minimap.shape[:2]
    scale = width / max(1, w)
    resized = cv2.resize(minimap, (width, max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
    out = (resized.astype(np.float32) * 0.82).astype(np.uint8)
    if map_visible:
        for index, detection in enumerate(candidates, 1):
            x1 = int(detection.x1 * scale)
            y1 = int(detection.y1 * scale)
            x2 = int(detection.x2 * scale)
            y2 = int(detection.y2 * scale)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            color = _team_color(detection.team)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), 7, color, 2, cv2.LINE_AA)
            label = f"{index:02d}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            tx = min(max(1, cx + 7), max(1, width - tw - 4))
            ty = min(max(th + 2, cy - 7), max(th + 2, out.shape[0] - 2))
            cv2.rectangle(out, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2), (8, 12, 18), -1)
            _put(out, label, (tx, ty), 0.38, WHITE, 1)

    banner = out.copy()
    cv2.rectangle(banner, (0, 0), (out.shape[1], 38), (8, 11, 17), -1)
    out = cv2.addWeighted(banner, 0.86, out, 0.14, 0)
    _put(out, "RAW DETECTOR CANDIDATES", (10, 16), 0.39, WHITE, 1)
    _put(out, f"showing {len(candidates)} / {total_count}", (10, 32), 0.34, MUTED, 1)
    if not map_visible:
        _put(out, "MAP NOT FOUND", (out.shape[1] // 2 - 55, out.shape[0] // 2), 0.48, RED, 1)
    return out


def draw_tactical(
    minimap: np.ndarray,
    tracks: list[TrackView],
    predictions: list[PredictionPoint],
    heatmap: np.ndarray,
    horizon_s: float,
    size: int = 720,
    map_visible: bool = True,
) -> np.ndarray:
    out = np.full((size, size, 3), BG, dtype=np.uint8)
    source_h, source_w = minimap.shape[:2]
    scale = min((size - 36) / max(1, source_w), (size - 82) / max(1, source_h))
    draw_w, draw_h = max(1, int(source_w * scale)), max(1, int(source_h * scale))
    ox, oy = (size - draw_w) // 2, 48 + (size - 82 - draw_h) // 2
    base = cv2.resize(minimap, (draw_w, draw_h), interpolation=cv2.INTER_CUBIC)
    base = (base.astype(np.float32) * 0.56).astype(np.uint8)
    out[oy:oy + draw_h, ox:ox + draw_w] = base

    if heatmap.size and float(heatmap.max()) > 1e-7:
        heat = cv2.resize(heatmap, (draw_w, draw_h), interpolation=cv2.INTER_CUBIC)
        heat = np.clip(heat, 0.0, 1.0) ** 0.78
        colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        roi = out[oy:oy + draw_h, ox:ox + draw_w]
        alpha = np.clip(heat * 0.72, 0.0, 0.72)[..., None]
        roi[:] = (colored.astype(np.float32) * alpha + roi.astype(np.float32) * (1 - alpha)).astype(np.uint8)

    grid_color = (38, 47, 64)
    for x in range(ox, ox + draw_w + 1, max(48, draw_w // 5)):
        cv2.line(out, (x, oy), (x, oy + draw_h), grid_color, 1, cv2.LINE_AA)
    for y in range(oy, oy + draw_h + 1, max(48, draw_h // 5)):
        cv2.line(out, (ox, y), (ox + draw_w, y), grid_color, 1, cv2.LINE_AA)
    cv2.rectangle(out, (ox, oy), (ox + draw_w, oy + draw_h), (57, 71, 93), 1, cv2.LINE_AA)

    def point(x: float, y: float) -> tuple[int, int]:
        native_x = x * source_w / MAP_REFERENCE_WIDTH
        native_y = y * source_h / MAP_REFERENCE_HEIGHT
        return int(ox + native_x * scale), int(oy + native_y * scale)

    for track in tracks:
        if len(track.trail) >= 2:
            pts = np.array([point(x, y) for x, y in track.trail], dtype=np.int32)
            cv2.polylines(out, [pts], False, _team_color(track.team), 2, cv2.LINE_AA)
        cx, cy = point(track.x, track.y)
        color = _team_color(track.team)
        cv2.circle(out, (cx, cy), 7, color, 2, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 2, color, -1, cv2.LINE_AA)
        _put(out, f"{'E' if track.team == 'enemy' else ('S' if track.team == 'self' else 'A')}{track.track_id}", (cx + 10, cy - 8), 0.41, color, 1)
        if track.missing_s > 0.65:
            _put(out, f"LOST {track.missing_s:0.1f}s", (cx + 10, cy + 14), 0.36, MUTED, 1)

    for prediction in predictions:
        px, py = point(prediction.x, prediction.y)
        color = _team_color(prediction.team)
        cv2.ellipse(
            out,
            (px, py),
            (max(4, int(prediction.sigma_major * scale)), max(3, int(prediction.sigma_minor * scale))),
            prediction.angle_deg,
            0,
            360,
            color,
            1,
            cv2.LINE_AA,
        )
        diamond = np.array([(px, py - 8), (px + 8, py), (px, py + 8), (px - 8, py)], np.int32)
        cv2.polylines(out, [diamond], True, color, 2, cv2.LINE_AA)
        _put(out, f"{prediction.confidence * 100:02.0f}%", (px + 10, py + 20), 0.36, color, 1)

    header = out.copy()
    cv2.rectangle(header, (0, 0), (size, 42), (8, 11, 17), -1)
    out = cv2.addWeighted(header, 0.84, out, 0.16, 0)
    _put(out, "PROBABILISTIC SITUATION FORECAST", (18, 27), 0.54, WHITE, 1)
    _put(out, f"HORIZON {horizon_s:0.1f}s", (size - 142, 27), 0.45, CYAN, 1)
    if not map_visible:
        _put(out, "OCCLUDED: BELIEF FROZEN", (18, 59), 0.40, RED, 1)
    _put(out, "Diamond = predicted mean   Ellipse = 1-sigma belief", (18, size - 16), 0.39, MUTED, 1)

    if not tracks:
        _put(out, "Waiting for confirmed tracks...", (size // 2 - 125, size // 2), 0.52, MUTED, 1)
    return out


def compose_snapshot(source: np.ndarray, minimap: np.ndarray, tactical: np.ndarray) -> np.ndarray:
    canvas = np.full((900, 1600, 3), BG, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (1600, 48), (8, 11, 17), -1)
    _put(canvas, "MOBA-VISION / LOCAL PIXEL ANALYSIS", (24, 30), 0.60, WHITE, 1)
    _put(canvas, "PROBABILISTIC SITUATION SNAPSHOT", (1268, 30), 0.46, CYAN, 1)

    def fit(image: np.ndarray, x: int, y: int, w: int, h: int) -> None:
        ih, iw = image.shape[:2]
        scale = min(w / max(1, iw), h / max(1, ih))
        dw, dh = max(1, int(iw * scale)), max(1, int(ih * scale))
        ox = x + (w - dw) // 2
        oy = y + (h - dh) // 2
        resized = cv2.resize(image, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        cv2.rectangle(canvas, (x - 1, y - 1), (x + w, y + h), (32, 44, 61), 1, cv2.LINE_AA)
        canvas[oy:oy + dh, ox:ox + dw] = resized

    _put(canvas, "PLAYER INPUT", (24, 78), 0.48, MUTED, 1)
    fit(source, 24, 92, 1040, 472)
    _put(canvas, "TACTICAL BELIEF", (1088, 78), 0.48, MUTED, 1)
    fit(tactical, 1088, 92, 488, 488)
    _put(canvas, "MINIMAP PERCEPTION", (24, 586), 0.48, MUTED, 1)
    fit(minimap, 24, 600, 340, 276)
    _put(canvas, "NOTE", (390, 618), 0.42, CYAN, 1)
    _put(canvas, "Heatmap is a belief distribution, not hidden ground truth.", (390, 650), 0.45, WHITE, 1)
    _put(canvas, "Static minimap objects are excluded during calibration.", (390, 682), 0.45, MUTED, 1)
    _put(canvas, "Generated locally from visible pixels only.", (390, 714), 0.45, MUTED, 1)
    return canvas
