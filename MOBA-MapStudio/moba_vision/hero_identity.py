from __future__ import annotations

import json
from functools import lru_cache

import cv2
import numpy as np

from .config import project_root


class HeroPortraitLibrary:
    """Official render portraits plus manually confirmed minimap references."""

    feature_size = 32
    minimap_minimum_score = 0.82
    minimap_minimum_margin = 0.045
    catalog_minimum_score = 0.94
    catalog_minimum_margin = 0.10
    inner_fraction = 0.78

    def __init__(self) -> None:
        self.asset_root = project_root() / "assets" / "hero_icons"
        self.catalog: dict[int, dict] = {}
        self.icons_rgb: dict[int, np.ndarray] = {}
        self.features: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.minimap_features: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        catalog_path = self.asset_root / "heroes.json"
        if not catalog_path.exists():
            return
        try:
            data = json.loads(catalog_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return

        for hero in data.get("heroes", []):
            hero_id = int(hero.get("hero_id", 0))
            image_path = self.asset_root / "avatars" / f"{hero_id}.jpg"
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if hero_id <= 0 or image is None:
                continue
            self.catalog[hero_id] = hero
            self.icons_rgb[hero_id] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.features[hero_id] = self._features(self._center_crop(image, 0.80))

        template_dir = self.asset_root / "minimap_templates"
        if template_dir.exists():
            for path in sorted(template_dir.glob("*.png")):
                try:
                    hero_id = int(path.name.split("_", 1)[0])
                except ValueError:
                    continue
                image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if image is None or hero_id not in self.catalog:
                    continue
                self.minimap_features.setdefault(hero_id, []).append(
                    self._features(self._center_crop(image, self.inner_fraction))
                )

    @staticmethod
    def _center_crop(image: np.ndarray, fraction: float) -> np.ndarray:
        height, width = image.shape[:2]
        crop_w = max(1, int(round(width * fraction)))
        crop_h = max(1, int(round(height * fraction)))
        x0 = max(0, (width - crop_w) // 2)
        y0 = max(0, (height - crop_h) // 2)
        return image[y0:y0 + crop_h, x0:x0 + crop_w]

    @classmethod
    def _features(cls, image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = cls.feature_size
        square = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(square, cv2.COLOR_BGR2LAB)
        gray = cv2.equalizeHist(cv2.cvtColor(square, cv2.COLOR_BGR2GRAY))
        hog = cv2.HOGDescriptor((size, size), (16, 16), (8, 8), (8, 8), 9).compute(gray)
        hog = hog.reshape(-1).astype(np.float32)
        hog /= max(1e-8, float(np.linalg.norm(hog)))

        chroma = cv2.calcHist([lab], [1, 2], None, [8, 8], [0, 256, 0, 256]).reshape(-1)
        chroma = chroma.astype(np.float32)
        chroma /= max(1e-8, float(chroma.sum()))

        # A small spatial colour descriptor distinguishes faces with similar
        # global colours while tolerating low-resolution blur and scaling.
        cells = np.empty((4, 4, 3), dtype=np.float32)
        for row in range(4):
            for column in range(4):
                tile = lab[row * 8:(row + 1) * 8, column * 8:(column + 1) * 8]
                cells[row, column] = tile.mean(axis=(0, 1))
        return hog, chroma, cells.reshape(-1)

    @staticmethod
    def _score(
        sample: tuple[np.ndarray, np.ndarray, np.ndarray],
        template: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> float:
        structure = float(np.dot(sample[0], template[0]))
        color = float(np.minimum(sample[1], template[1]).sum())
        spatial_delta = float(np.mean(np.abs(sample[2] - template[2])))
        spatial = float(np.exp(-spatial_delta / 36.0))
        return 0.45 * structure + 0.30 * color + 0.25 * spatial

    def name(self, hero_id: int | None) -> str | None:
        if hero_id is None:
            return None
        hero = self.catalog.get(int(hero_id))
        return str(hero.get("name")) if hero else None

    def icon(self, hero_id: int | None) -> np.ndarray | None:
        if hero_id is None:
            return None
        return self.icons_rgb.get(int(hero_id))

    def identify_circle(
        self,
        minimap: np.ndarray,
        center_x: int,
        center_y: int,
        radius: int,
    ) -> tuple[int | None, str | None, float]:
        """Identify from confirmed in-game references before using catalog art.

        Match references come from manually identified map frames. They are used
        only for recognition; output rendering always uses the official portrait.
        The general catalogue fallback is deliberately strict because hero skins
        often differ from the default catalogue portrait.
        """
        if minimap is None or minimap.size == 0 or (not self.features and not self.minimap_features):
            return None, None, 0.0
        side = max(12, int(round(radius * 2.0)))
        half = side // 2
        height, width = minimap.shape[:2]
        x0, x1 = max(0, center_x - half), min(width, center_x + half + 1)
        y0, y1 = max(0, center_y - half), min(height, center_y + half + 1)
        patch = minimap[y0:y1, x0:x1]
        if patch.shape[0] < 8 or patch.shape[1] < 8:
            return None, None, 0.0

        sample = self._features(self._center_crop(patch, self.inner_fraction))
        manual_scores: list[tuple[float, int]] = []
        for hero_id, templates in self.minimap_features.items():
            score = max(self._score(sample, template) for template in templates)
            manual_scores.append((score, hero_id))
        manual_scores.sort(reverse=True)
        if manual_scores:
            best_score, best_id = manual_scores[0]
            second_score = manual_scores[1][0] if len(manual_scores) > 1 else 0.0
            if (
                best_score >= self.minimap_minimum_score
                and best_score - second_score >= self.minimap_minimum_margin
            ):
                return best_id, self.name(best_id), float(best_score)

        catalog_scores = sorted(
            ((self._score(sample, template), hero_id) for hero_id, template in self.features.items()),
            reverse=True,
        )
        if not catalog_scores:
            return None, None, float(manual_scores[0][0]) if manual_scores else 0.0
        best_score, best_id = catalog_scores[0]
        second_score = catalog_scores[1][0] if len(catalog_scores) > 1 else 0.0
        if (
            best_score >= self.catalog_minimum_score
            and best_score - second_score >= self.catalog_minimum_margin
        ):
            return best_id, self.name(best_id), float(best_score)
        return None, None, float(best_score)


@lru_cache(maxsize=1)
def hero_portraits() -> HeroPortraitLibrary:
    return HeroPortraitLibrary()
