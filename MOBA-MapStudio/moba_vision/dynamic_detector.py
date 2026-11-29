from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig, project_root
from .coordinates import MAP_REFERENCE_HEIGHT, MAP_REFERENCE_WIDTH


class DynamicBlobDetector:
    """Lightweight dynamic-object baseline for the player-visible minimap.

    Hero circles are handled by the current-frame image detector. This class finds small
    team-coloured minion dots and yellow jungle/buff markers.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.reference_width = MAP_REFERENCE_WIDTH
        self.reference_height = MAP_REFERENCE_HEIGHT
        self._static_objects = self._load_static_objects()
        self._objective_sites = self._load_objectives()
        self._camp_sites = self._load_camps()
        self._tower_states: dict[str, dict] = {}
        self._minion_cache: dict[tuple[str, str], list[dict]] = {}
        self._lane_data = self._load_lanes()

    def _load_static_objects(self) -> list[dict]:
        path = project_root() / 'assets' / 'map_data' / 'static_objects.json'
        if not path.exists():
            return []
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            return data.get('towers', []) + data.get('neutral_objectives', [])
        except Exception:
            return []

    def detect(
        self,
        minimap: np.ndarray,
        hero_centers: list[tuple[float, float]] | None = None,
        observed_centers: list[tuple[float, float]] | None = None,
        now: float | None = None,
    ) -> dict:
        if minimap is None or minimap.size == 0:
            return self._empty()
        now = float(now if now is not None else time.monotonic())
        source_h, source_w = minimap.shape[:2]
        if (source_w, source_h) != (self.reference_width, self.reference_height):
            minimap = cv2.resize(
                minimap,
                (self.reference_width, self.reference_height),
                interpolation=cv2.INTER_NEAREST,
            )
        h, w = minimap.shape[:2]
        sx = sy = 1.0
        hsv = cv2.cvtColor(minimap, cv2.COLOR_BGR2HSV)
        if float(hsv[:, :, 2].mean()) < 100:
            hsv[:, :, 2] = cv2.createCLAHE(3.0, (8, 8)).apply(hsv[:, :, 2])
        close_kernel_size = 1  # Keep individual soldiers as separate lane dots.
        masks = {
            'enemy': cv2.bitwise_or(
                cv2.inRange(hsv, (0, 95, 72), (25, 255, 255)),
                cv2.inRange(hsv, (153, 95, 72), (179, 255, 255)),
            ),
            'ally': cv2.inRange(hsv, (76, 92, 75), (137, 255, 255)),
        }
        result = self._empty()
        result['towers'], result['destroyed_towers'] = self._detect_towers(
            minimap, hsv, sx, sy, observed_centers or [], now
        )
        result['objectives'] = self._detect_objectives(minimap, hsv, sx, sy)
        result['buffs'], result['jungle_monsters'] = self._detect_fixed_camps(hsv, sx, sy)
        max_wave_minions = max(1, int(self._lane_data.get('max_minions_per_wave', 6)))
        min_wave_minions = max(1, int(self._lane_data.get('min_minions_per_wave', 2)))
        wave_gap = float(self._lane_data.get('max_progress_gap_per_wave', 28.0))
        route_tolerance = float(self._lane_data.get('max_distance_from_centerline', 9.0))
        for team, key in (('enemy', 'enemy_minions'), ('ally', 'ally_minions')):
            candidates = self._components(masks[team], min_pixels=4, kernel_size=close_kernel_size)
            lane_candidates: dict[str, list[dict]] = {}
            for item in candidates:
                cx, cy = item['x'], item['y']
                ref_x, ref_y = cx * sx, cy * sy
                if hero_centers and any(math.hypot(ref_x - hx, ref_y - hy) < 10 for hx, hy in hero_centers):
                    continue
                if self._near_static(ref_x, ref_y):
                    continue
                # Blob limits are expressed in canonical-map pixels so a 362px
                # crop and a 905px crop receive the same treatment.
                ref_w, ref_h = item['w'] * sx, item['h'] * sy
                ref_area = item['bbox_area'] * sx * sy
                aspect = ref_w / max(1.0, ref_h)
                if not (
                    4.0 <= ref_area <= 300.0
                    and 1.5 <= ref_w <= 18.0
                    and 1.5 <= ref_h <= 18.0
                    and 0.32 <= aspect <= 3.0
                ):
                    continue
                lane, lane_distance, progress = self._nearest_lane(ref_x, ref_y)
                if lane is None or lane_distance > route_tolerance:
                    continue
                item.update(
                    x=round(ref_x, 2),
                    y=round(ref_y, 2),
                    lane=lane,
                    progress=progress,
                    score=round(min(1.0, 0.45 + ref_area / 220.0), 3),
                )
                lane_candidates.setdefault(lane, []).append(item)

            # Cluster candidates by their distance along the lane. Isolated
            # color specks are not treated as a minion wave.
            lanes_to_process = set(lane_candidates)
            lanes_to_process.update(lane for cached_team, lane in self._minion_cache if cached_team == team)
            for lane in lanes_to_process:
                cache_key = (team, lane)
                history = self._minion_cache.get(cache_key, [])
                fresh = lane_candidates.get(lane, [])
                matched_history: set[int] = set()
                lane_items: list[dict] = []
                for item in fresh:
                    nearest_index = min(
                        (index for index in range(len(history)) if index not in matched_history),
                        key=lambda index: math.hypot(
                            item['x'] - history[index]['x'], item['y'] - history[index]['y']
                        ),
                        default=-1,
                    )
                    distance = (
                        math.hypot(
                            item['x'] - history[nearest_index]['x'],
                            item['y'] - history[nearest_index]['y'],
                        )
                        if nearest_index >= 0
                        else float('inf')
                    )
                    if nearest_index >= 0 and distance <= 7.0:
                        matched_history.add(nearest_index)
                        prior = history[nearest_index]
                        item['hits'] = min(3, int(prior.get('hits', 1)) + 1)
                    else:
                        item['hits'] = 1
                    item['seen_at'] = now
                    lane_items.append(item)
                for index, old_item in enumerate(history):
                    if index in matched_history:
                        continue
                    if now - float(old_item.get('seen_at', 0.0)) <= 0.25:
                        lane_items.append(old_item)
                self._minion_cache[cache_key] = lane_items

                unique: list[dict] = []
                for item in sorted(lane_items, key=lambda entry: entry['score'], reverse=True):
                    if any(math.hypot(item['x'] - kept['x'], item['y'] - kept['y']) < 3.5 for kept in unique):
                        continue
                    unique.append(item)
                unique.sort(key=lambda entry: entry['progress'])
                waves: list[list[dict]] = []
                # Require the same coloured marker to be seen on two adjacent
                # analysis samples before treating it as a minion. This removes
                # single-frame lane specks without inventing hidden units.
                confirmed = [item for item in unique if int(item.get('hits', 1)) >= 2]
                for item in confirmed:
                    if not waves or item['progress'] - waves[-1][-1]['progress'] > wave_gap:
                        waves.append([])
                    waves[-1].append(item)
                for wave_index, wave in enumerate(waves, 1):
                    if len(wave) < min_wave_minions:
                        continue
                    wave.sort(key=lambda entry: entry['score'], reverse=True)
                    selected = sorted(wave[:max_wave_minions], key=lambda entry: entry['progress'])
                    for index, item in enumerate(selected, 1):
                        item['label'] = f"{lane}第{wave_index}波-{index:02d}"
                        result[key].append(item)

        return result

    def _detect_fixed_camps(
        self,
        hsv: np.ndarray,
        sx: float,
        sy: float,
    ) -> tuple[list[dict], list[dict]]:
        """Read only this frame at known, symmetry-complete camp coordinates."""
        buffs: list[dict] = []
        monsters: list[dict] = []
        for group, target in (('buff_sites', buffs), ('jungle_camps', monsters)):
            for site in self._camp_sites.get(group, []):
                radius = float(site.get('radius', 7.0))
                pixel_evidence = self._site_has_icon(
                    hsv,
                    site,
                    sx,
                    sy,
                    (12, 65, 70),
                    (48, 255, 255),
                    min_area=8.0 if group == 'buff_sites' else 5.0,
                )
                # Camp state is determined only by yellow pixels near this fixed
                # coordinate. A hero candidate must not suppress visible camp pixels.
                if not pixel_evidence:
                    continue
                if group == 'buff_sites':
                    item = {
                        'x': float(site['x']),
                        'y': float(site['y']),
                        'label': str(site.get('name', site.get('id', 'Buff'))),
                        'buff_type': str(site.get('buff_type', 'red')),
                        'score': 0.88,
                        'state': 'present',
                    }
                else:
                    item = {
                        'x': float(site['x']),
                        'y': float(site['y']),
                        'label': str(site.get('id', '野怪营地')),
                        'score': 0.88,
                        'state': 'present',
                    }
                target.append(item)
        return buffs, monsters

    @staticmethod
    def _site_has_icon(
        hsv: np.ndarray,
        site: dict,
        sx: float,
        sy: float,
        lower_hsv: tuple[int, int, int],
        upper_hsv: tuple[int, int, int],
        min_area: float,
    ) -> bool:
        """Require a compact yellow component close to a fixed camp center."""
        h, w = hsv.shape[:2]
        cx = float(site['x']) / sx
        cy = float(site['y']) / sy
        radius = float(site.get('radius', 7.0))
        rx = max(3, int(round(radius / sx)))
        ry = max(3, int(round(radius / sy)))
        x0, x1 = max(0, int(cx) - rx), min(w, int(cx) + rx + 1)
        y0, y1 = max(0, int(cy) - ry), min(h, int(cy) + ry + 1)
        patch = hsv[y0:y1, x0:x1]
        if patch.size == 0:
            return False
        mask = cv2.inRange(patch, lower_hsv, upper_hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        for index in range(1, count):
            pixels = int(stats[index, cv2.CC_STAT_AREA])
            area_ref = pixels * sx * sy
            if area_ref < min_area or area_ref > max(190.0, radius * radius * 1.8):
                continue
            dx = (float(centroids[index, 0]) + x0 - cx) * sx
            dy = (float(centroids[index, 1]) + y0 - cy) * sy
            if math.hypot(dx, dy) <= max(6.0, radius * 0.72):
                return True
        return False

    def _detect_towers(
        self,
        minimap: np.ndarray,
        hsv: np.ndarray,
        sx: float,
        sy: float,
        observed_centers: list[tuple[float, float]],
        now: float,
    ) -> tuple[list[dict], list[dict]]:
        towers = []
        destroyed = []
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
            key = f"{tower.get('team')}:{tower.get('tier')}:{float(tower['x']):.2f}:{float(tower['y']):.2f}"
            state = self._tower_states.setdefault(
                key,
                {'alive': True, 'missing_since': None, 'last_score': 0.42, 'observed_once': False},
            )
            occluded = any(
                abs(float(cx) - float(tower['x'])) <= max(12.0, float(tower.get('w', 16)) * 0.62)
                and abs(float(cy) - float(tower['y'])) <= max(14.0, float(tower.get('h', 24)) * 0.62)
                for cx, cy in observed_centers
            )
            pixel_evidence = density >= 0.075
            if pixel_evidence and not occluded:
                state.update(alive=True, missing_since=None, last_score=min(1.0, density * 2.2), observed_once=True)
            elif occluded:
                state['missing_since'] = None
            elif not occluded and state['alive']:
                if state['missing_since'] is None:
                    state['missing_since'] = now
                if now - float(state['missing_since']) >= 4.0:
                    state.update(alive=False, missing_since=None)

            item = {
                **tower,
                'score': round(float(state['last_score']) if pixel_evidence else min(0.62, float(state['last_score'])), 3),
                'state': 'visible' if pixel_evidence and not occluded else ('occluded' if occluded else 'remembered'),
                'inferred': not (pixel_evidence and not occluded),
            }
            if state['alive']:
                towers.append(item)
            else:
                destroyed.append({**item, 'state': 'destroyed', 'score': 0.0})
        return towers, destroyed

    def _detect_objectives(self, minimap: np.ndarray, hsv: np.ndarray, sx: float, sy: float) -> list[dict]:
        h, w = hsv.shape[:2]
        found = []
        for camp in self._objective_sites:
            bbox = camp.get('bbox')
            if bbox and len(bbox) == 4:
                bx, by, bw, bh = [float(value) for value in bbox]
                # The filled objective art occupies the center; countdown rings
                # and outline-only respawn states mostly sit outside this box.
                x0 = max(0, int((bx + bw * 0.24) / sx))
                x1 = min(w, int((bx + bw * 0.76) / sx) + 1)
                y0 = max(0, int((by + bh * 0.24) / sy))
                y1 = min(h, int((by + bh * 0.76) / sy) + 1)
            else:
                x, y = float(camp['x']) / sx, float(camp['y']) / sy
                radius_x, radius_y = max(8, int(10 / sx)), max(8, int(10 / sy))
                x0, x1 = max(0, int(x-radius_x)), min(w, int(x+radius_x+1))
                y0, y1 = max(0, int(y-radius_y)), min(h, int(y+radius_y+1))
            patch = hsv[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            if int(camp.get('id', 1)) == 1:
                mask = cv2.inRange(patch, (15, 95, 90), (43, 255, 255))
                label = '中立目标 1'
            else:
                mask = cv2.inRange(patch, (118, 75, 75), (176, 255, 255))
                label = '中立目标 2'
            density = float(np.count_nonzero(mask)) / max(1, patch.shape[0] * patch.shape[1])
            min_component = max(4, int(round(9.0 / max(0.01, sx * sy))))
            components, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            largest = max((int(stats[index, cv2.CC_STAT_AREA]) for index in range(1, components)), default=0)
            if density >= 0.12 and largest >= min_component:
                item = {'x': float(camp['x']), 'y': float(camp['y']), 'label': label, 'score': round(min(1.0, density * 2.0), 3)}
                found.append(item)
        return found

    def _load_objectives(self) -> list[dict]:
        path = project_root() / 'assets' / 'map_data' / 'static_objects.json'
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding='utf-8')).get('neutral_objectives', [])
        except Exception:
            return []

    def _load_camps(self) -> dict:
        path = project_root() / 'assets' / 'map_data' / 'static_objects.json'
        if not path.exists():
            return {'jungle_camps': [], 'buff_sites': []}
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            coordinates = data.get('coordinate_system', {})
            width = int(coordinates.get('width', MAP_REFERENCE_WIDTH))
            height = int(coordinates.get('height', MAP_REFERENCE_HEIGHT))

            def include_opposite_side(sites: list[dict], group: str) -> list[dict]:
                """The two jungles are 180-degree rotations of one another."""
                result = [dict(site) for site in sites]
                for site in sites:
                    mirrored = dict(site)
                    mirrored['id'] = f"{site.get('id', group)}_opposite"
                    mirrored['x'] = max(0.0, min(float(width - 1), float(width - 1) - float(site['x'])))
                    mirrored['y'] = max(0.0, min(float(height - 1), float(height - 1) - float(site['y'])))
                    mirrored['side'] = 'opposite'
                    # Avoid adding a duplicate if the coordinate file is later
                    # expanded to include both teams explicitly.
                    if any(
                        math.hypot(float(existing['x']) - float(mirrored['x']), float(existing['y']) - float(mirrored['y'])) < 6.0
                        for existing in result
                    ):
                        continue
                    result.append(mirrored)
                return result

            return {
                'jungle_camps': include_opposite_side(data.get('jungle_camps', []), 'camp'),
                'buff_sites': include_opposite_side(data.get('buff_sites', []), 'buff'),
            }
        except Exception:
            return {'jungle_camps': [], 'buff_sites': []}

    def _load_lanes(self) -> dict:
        path = project_root() / 'assets' / 'map_data' / 'minion_lanes.json'
        if not path.exists():
            return {
                'lanes': {},
                'max_minions_per_wave': 6,
                'min_minions_per_wave': 2,
                'max_progress_gap_per_wave': 28.0,
                'max_distance_from_centerline': 9.0,
            }
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            return {
                'lanes': {},
                'max_minions_per_wave': 6,
                'min_minions_per_wave': 2,
                'max_progress_gap_per_wave': 28.0,
                'max_distance_from_centerline': 9.0,
            }

    def _nearest_lane(self, x: float, y: float) -> tuple[str | None, float, float]:
        best_lane, best_distance, best_progress = None, float('inf'), 0.0
        for lane, raw_points in self._lane_data.get('lanes', {}).items():
            points = [(float(point[0]), float(point[1])) for point in raw_points]
            progress = 0.0
            for start, end in zip(points, points[1:]):
                dx, dy = end[0] - start[0], end[1] - start[1]
                length_sq = dx * dx + dy * dy
                if length_sq <= 1e-9:
                    continue
                fraction = max(0.0, min(1.0, ((x - start[0]) * dx + (y - start[1]) * dy) / length_sq))
                nearest_x = start[0] + fraction * dx
                nearest_y = start[1] + fraction * dy
                distance = math.hypot(x - nearest_x, y - nearest_y)
                segment_length = math.sqrt(length_sq)
                if distance < best_distance:
                    best_lane = lane
                    best_distance = distance
                    best_progress = progress + fraction * segment_length
                progress += segment_length
        return best_lane, best_distance, best_progress

    def _components(self, mask: np.ndarray, min_pixels: int = 8, kernel_size: int = 3) -> list[dict]:
        if kernel_size > 1:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        items = []
        for index in range(1, count):
            x, y, w, h, area = stats[index]
            if area < min_pixels:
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
        return {
            'enemy_minions': [], 'ally_minions': [], 'jungle_monsters': [],
            'buffs': [], 'towers': [], 'destroyed_towers': [], 'objectives': [],
        }
