from __future__ import annotations

import cv2
import numpy as np

from .config import project_root


class MapPrior:
    """Static minimap background, wall mask and visibility template."""

    def __init__(self):
        root = project_root()
        # This captured image is only a detector template. It is never used to draw
        # the rebuilt map; the display map is rendered from the SVG master.
        self.base_path = root / "data" / "reference" / "map_presence_template.png"
        self.wall_path = root / "models" / "vector_wall_mask.png"
        self.base = cv2.imread(str(self.base_path)) if self.base_path.exists() else None
        self.wall = cv2.imread(str(self.wall_path), cv2.IMREAD_GRAYSCALE) if self.wall_path.exists() else None
        self._base_gray = None
        self._base_size = None

    def locate(self, frame: np.ndarray) -> tuple[tuple[int, int, int, int] | None, float]:
        """Search the upper-left HUD area for the minimap at common phone scales."""
        if self.base is None or frame is None or frame.size == 0:
            return None, 0.0
        fh, fw = frame.shape[:2]
        search = frame[:max(1, int(fh * 0.64)), :max(1, int(fw * 0.58))]
        ref = cv2.cvtColor(self.base, cv2.COLOR_BGR2GRAY)
        search_gray = cv2.cvtColor(search, cv2.COLOR_BGR2GRAY)
        best_score = -1.0
        best_rect = None
        # Minimap size varies with phone aspect ratio, stream scaling and HUD scale.
        # A second, smaller pass handles a scrcpy child rendered below its requested
        # size by Windows DPI scaling.
        scale_passes = (np.linspace(0.46, 1.08, 16), np.linspace(0.22, 0.45, 9))
        for scale_index, factors in enumerate(scale_passes):
            if scale_index and best_score >= 0.34:
                break
            for factor in factors:
                tw = int(round(ref.shape[1] * factor))
                th = int(round(ref.shape[0] * factor))
                if tw < 80 or th < 80 or tw >= search.shape[1] or th >= search.shape[0]:
                    continue
                template = cv2.resize(ref, (tw, th), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
                scores = cv2.matchTemplate(search_gray, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(scores)
                if score > best_score:
                    best_score = float(score)
                    best_rect = (loc[0], loc[1], tw, th)
        if best_score < 0.34:
            return None, max(0.0, best_score)
        return best_rect, best_score

    def resize_to(self, shape: tuple[int, int]) -> tuple[np.ndarray | None, np.ndarray | None]:
        h, w = shape[:2]
        base = None
        wall = None
        if self.base is not None:
            base = cv2.resize(self.base, (w, h), interpolation=cv2.INTER_AREA)
            base_gray = cv2.GaussianBlur(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), (7, 7), 0)
            self._base_gray = cv2.equalizeHist(base_gray)
            self._base_size = (w, h)
        if self.wall is not None:
            wall = cv2.resize(self.wall, (w, h), interpolation=cv2.INTER_NEAREST)
            wall = (wall > 127).astype(np.float32)
        return base, wall

    def visibility(self, minimap: np.ndarray) -> tuple[bool, float]:
        if self.base is None:
            # Fail closed: without a reference we cannot claim the ROI is a map.
            return False, 0.0
        h, w = minimap.shape[:2]
        if self._base_gray is None or self._base_size != (w, h):
            self.resize_to((h, w))
        gray = cv2.equalizeHist(cv2.GaussianBlur(cv2.cvtColor(minimap, cv2.COLOR_BGR2GRAY), (7, 7), 0))
        if gray.std() < 1.0 or self._base_gray is None:
            return False, 0.0
        correlation = float(np.corrcoef(self._base_gray.ravel(), gray.ravel())[0, 1])
        correlation = max(-1.0, min(1.0, correlation))
        # Contrast normalization tolerates night/death overlays and UI dimming.
        # Dynamic units alter only small parts of the terrain patch; non-map
        # screens still have low structure correlation against the template.
        return correlation >= 0.30, correlation

    @staticmethod
    def passability(wall: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
        if wall is None:
            return np.ones((shape[0], shape[1]), dtype=np.float32)
        passable = 1.0 - wall
        return np.clip(passable * 0.82 + 0.18, 0.18, 1.0).astype(np.float32)
