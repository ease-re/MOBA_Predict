from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig, project_root


class DynamicBlobDetector:
    """Lightweight dynamic-object baseline for the player-visible minimap.

    Hero circles are handled by the main detector/tracker. This class finds small
    team-coloured minion dots and yellow jungle/buff markers.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.reference_width = 362
        self.reference_height = 355
        self._static_objects = self._load_static_objects()
        self._objective_sites = self._load_objectives()
        self._reference_base = self._load_reference_base()

    def _load_static_objects(self) -> list[dict]:
        path = project_root() / 'assets' / 'map_data' / 'static_objects.json'
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            return data.get('towers', []) + data.get('neutral_objectives', [])
        except Exception:
            return []


    def _load_reference_base(self):
        candidates = [
            project_root() / 'data' / 'reference' / 'map_presence_template.png',
        ]
        for path in candidates:
            if path.exists():
                image = cv2.imread(str(path))
                if image is not None:
                    return cv2.resize(image, (self.reference_width, self.reference_height), interpolation=cv2.INTER_AREA)
        return None

    def _motion_mask(self, minimap: np.ndarray) -> np.ndarray | None:
        if self._reference_base is None:
            return None
        base = cv2.resize(self._reference_base, (minimap.shape[1], minimap.shape[0]), interpolation=cv2.INTER_AREA)
        current = minimap.astype(np.float32)
        reference = base.astype(np.float32)
        # Compensate for global lighting differences caused by death overlays/recording.
        reference += current.mean(axis=(0, 1), keepdims=True) - reference.mean(axis=(0, 1), keepdims=True)
        diff = np.max(np.abs(current - reference), axis=2)
        mask = (diff > 19).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    def detect(self, minimap: np.ndarray, track_centers: list[tuple[float, float]] | None = None) -> dict:
        if minimap is None or minimap.size == 0:
            return self._empty()
        h, w = minimap.shape[:2]
        sx = self.reference_width / max(1, w)
        sy = self.reference_height / max(1, h)
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 2].mean()) < 100:
            hsv[:, :, 2] = cv2.createCLAHE(3.0, (8, 8)).apply(hsv[:, :, 2])
        motion = self._motion_mask(minimap)
        masks = {
            'enemy': cv2.bitwise_or(
                cv2.inRange(hsv, (0, 145, 100), (24, 255, 255)),
                cv2.inRange(hsv, (155, 145, 100), (179, 255, 255)),
            ),
            'ally': cv2.inRange(hsv, (82, 125, 85), (134, 255, 255)),
            'jungle': cv2.inRange(hsv, (17, 130, 110), (42, 255, 255)),
        }
        result = self._empty()
        result['towers'] = self._detect_towers(minimap, hsv, sx, sy)
        result['objectives'] = self._detect_objectives(minimap, hsv, sx, sy)
        for team, key in (('enemy', 'enemy_minions'), ('ally', 'ally_minions')):
            candidates = self._components(masks[team])
            filtered = []
            for item in candidates:
                cx, cy = item['x'], item['y']
                ref_x, ref_y = cx * sx, cy * sy
                if track_centers and any(math.hypot(ref_x - tx, ref_y - ty) < 19 for tx, ty in track_centers):
                    continue
                if self._near_static(ref_x, ref_y):
                    continue
                if motion is not None:
                    x0, y0 = max(0, int(cx) - item['w']), max(0, int(cy) - item['h'])
                    x1, y1 = min(w, int(cx) + item['w'] + 1), min(h, int(cy) + item['h'] + 1)
                    patch = motion[y0:y1, x0:x1]
                    if patch.size == 0 or float((patch > 0).mean()) < 0.10:
                        continue
                area = item['bbox_area']
                aspect = item['w'] / max(1.0, item['h'])
                if not (70 <= area <= 900 and 4 <= item['w'] <= 32 and 4 <= item['h'] <= 32 and 0.35 <= aspect <= 2.8):
                    continue
                item['score'] = round(min(1.0, 0.45 + area / 1800.0), 3)
                pad_x, pad_y = max(3, item['w']), max(3, item['h'])
                bounds = (max(0, int(cx-pad_x)), max(0, int(cy-pad_y)), min(w, int(cx+pad_x+1)), min(h, int(cy+pad_y+1)))
                self._attach_sprite(item, minimap, masks[team], bounds, sx, sy)
                filtered.append(item)
            filtered.sort(key=lambda item: item['score'], reverse=True)
            result[key] = filtered[:15]

        yellow = self._components(masks['jungle'])
        for item in yellow:
            area = item['bbox_area']
            if not (45 <= area <= 1300 and 4 <= item['w'] <= 38 and 4 <= item['h'] <= 38):
                continue
            ref_x, ref_y = item['x'] * sx, item['y'] * sy
            if self._near_static(ref_x, ref_y, radius=8):
                continue
            if motion is not None:
                x0, y0 = max(0, int(item['x']) - item['w']), max(0, int(item['y']) - item['h'])
                x1, y1 = min(w, int(item['x']) + item['w'] + 1), min(h, int(item['y']) + item['h'] + 1)
                patch = motion[y0:y1, x0:x1]
                if patch.size == 0 or float((patch > 0).mean()) < 0.08:
                    continue
            aspect = item['w'] / max(1.0, item['h'])
            if not (0.35 <= aspect <= 2.8):
                continue
            if abs(ref_x - 181.0) <= 13.0:
                item['label'] = f"RED_BUFF_{len(result['buffs']) + 1}"
                item['buff_type'] = 'red'
                result['buffs'].append(item)
            elif abs(ref_y - 177.5) <= 13.0:
                item['label'] = f"BLUE_BUFF_{len(result['buffs']) + 1}"
                item['buff_type'] = 'blue'
                result['buffs'].append(item)
            else:
                item['label'] = f"J{len(result['jungle_monsters']) + 1}"
                result['jungle_monsters'].append(item)
            pad_x, pad_y = max(4, item['w']), max(4, item['h'])
            bounds = (max(0, int(item['x']-pad_x)), max(0, int(item['y']-pad_y)), min(w, int(item['x']+pad_x+1)), min(h, int(item['y']+pad_y+1)))
            self._attach_sprite(item, minimap, masks['jungle'], bounds, sx, sy)
        result['buffs'] = result['buffs'][:2]
        result['jungle_monsters'] = result['jungle_monsters'][:12]
        return result

    def _detect_towers(self, minimap: np.ndarray, hsv: np.ndarray, sx: float, sy: float) -> list[dict]:
        towers = []
        h, w = hsv.shape[:2]
        red_full = cv2.inRange(hsv, (0, 85, 70), (25, 255, 255)) | cv2.inRange(hsv, (155, 85, 70), (179, 255, 255))
        # The minimap river is also blue, but much less saturated than the
        # cyan structure markers. Keep the background out of captured sprites.
        blue_full = cv2.inRange(hsv, (82, 125, 85), (134, 255, 255))
        for tower in self._static_objects:
            if 'tier' not in tower:
                continue
            x, y = float(tower['x']) / sx, float(tower['y']) / sy
            rx = max(5, int(float(tower.get('w', 16)) / sx * 0.52))
            ry = max(7, int(float(tower.get('h', 24)) / sy * 0.52))
            x0, x1 = max(0, int(x-rx)), min(w, int(x+rx+1))
            y0, y1 = max(0, int(y-ry)), min(h, int(y+ry+1))
            patch = hsv[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            expected = (red_full if tower.get('team') == 'enemy' else blue_full)[y0:y1, x0:x1]
            density = float(np.count_nonzero(expected)) / max(1, patch.shape[0] * patch.shape[1])
            if density >= 0.075:
                item = {**tower, 'score': round(min(1.0, density * 2.2), 3)}
                # The player portrait overlaps this one allied base tower in the
                # reference HUD. Avoid cutting portrait pixels into its marker;
                # the renderer uses the clean vector tower glyph for this site.
                if not (float(tower['x']) < 65 and float(tower['y']) > 295):
                    self._attach_sprite(item, minimap, red_full if tower.get('team') == 'enemy' else blue_full, (x0, y0, x1, y1), sx, sy)
                towers.append(item)
        return towers

    def _detect_objectives(self, minimap: np.ndarray, hsv: np.ndarray, sx: float, sy: float) -> list[dict]:
        h, w = hsv.shape[:2]
        found = []
        for camp in self._objective_sites:
            x, y = float(camp['x']) / sx, float(camp['y']) / sy
            radius_x, radius_y = max(8, int(20 / sx)), max(8, int(20 / sy))
            patch = hsv[max(0, int(y-radius_y)):min(h, int(y+radius_y+1)), max(0, int(x-radius_x)):min(w, int(x+radius_x+1))]
            if patch.size == 0:
                continue
            if int(camp.get('id', 1)) == 1:
                mask = cv2.inRange(patch, (15, 55, 75), (43, 255, 255))
                label = '中立目标 1'
            else:
                mask = cv2.inRange(patch, (118, 30, 65), (176, 255, 255))
                label = '中立目标 2'
            density = float(np.count_nonzero(mask)) / max(1, patch.shape[0] * patch.shape[1])
            if density >= 0.07:
                item = {'x': float(camp['x']), 'y': float(camp['y']), 'label': label, 'score': round(min(1.0, density * 2.0), 3)}
                x0, x1 = max(0, int(x-radius_x)), min(w, int(x+radius_x+1))
                y0, y1 = max(0, int(y-radius_y)), min(h, int(y+radius_y+1))
                full_mask = cv2.inRange(hsv, (15, 55, 75), (43, 255, 255)) if int(camp.get('id', 1)) == 1 else cv2.inRange(hsv, (118, 30, 65), (176, 255, 255))
                self._attach_sprite(item, minimap, full_mask, (x0, y0, x1, y1), sx, sy)
                found.append(item)
        return found

    @staticmethod
    def _attach_sprite(item: dict, minimap: np.ndarray, mask: np.ndarray, bounds: tuple[int, int, int, int], sx: float, sy: float) -> None:
        x0, y0, x1, y1 = bounds
        patch = minimap[y0:y1, x0:x1]
        seed = mask[y0:y1, x0:x1]
        if patch.size == 0 or seed.size == 0 or not np.any(seed):
            return
        contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [contour for contour in contours if cv2.contourArea(contour) >= 1]
        if not contours:
            return
        points = np.vstack(contours)
        hull = cv2.convexHull(points)
        alpha = np.zeros(seed.shape, np.uint8)
        cv2.drawContours(alpha, [hull], -1, 255, cv2.FILLED)
        alpha = cv2.dilate(alpha, np.ones((3, 3), np.uint8), iterations=1)
        coords = cv2.findNonZero(alpha)
        if coords is None:
            return
        bx, by, bw, bh = cv2.boundingRect(coords)
        cutout = patch[by:by+bh, bx:bx+bw]
        cutout_alpha = alpha[by:by+bh, bx:bx+bw]
        rgba = cv2.cvtColor(cutout, cv2.COLOR_BGR2RGBA)
        rgba[:, :, 3] = cutout_alpha
        item['sprite_rgba'] = rgba
        item['render_w'] = float(bw * sx)
        item['render_h'] = float(bh * sy)

    def _load_objectives(self) -> list[dict]:
        path = project_root() / 'assets' / 'map_data' / 'static_objects.json'
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding='utf-8')).get('neutral_objectives', [])
        except Exception:
            return []

    def _components(self, mask: np.ndarray) -> list[dict]:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        items = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < 25:
                continue
            cx, cy = centroids[index]
            items.append({
                'x': round(float(cx), 2),
                'y': round(float(cy), 2),
                'w': int(w),
                'h': int(h),
                'bbox_area': int(w * h),
                'pixels': int(area),
            })
        return items

    def _near_static(self, x: float, y: float, radius: float = 12.0) -> bool:
        return any(math.hypot(x - float(obj.get('x', -999)), y - float(obj.get('y', -999))) < radius for obj in self._static_objects)

    @staticmethod
    def _empty() -> dict:
        return {'enemy_minions': [], 'ally_minions': [], 'jungle_monsters': [], 'buffs': [], 'towers': [], 'objectives': []}
