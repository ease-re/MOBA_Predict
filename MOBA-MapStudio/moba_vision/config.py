from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


def project_root() -> Path:
    """Return the directory containing app.py or the packaged executable."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


@dataclass
class AppConfig:
    # Normalized minimap ROI: x, y, width, height.
    roi: list[float] = field(default_factory=lambda: [95 / 2376, 0 / 1080, 362 / 2376, 355 / 1080])
    horizon: float = 3.0
    target_fps: int = 15
    detector_conf: float = 0.28
    min_player_bbox_area: int = 850
    max_player_bbox_area: int = 3800
    adaptive_brightness: bool = True
    occlusion_filter_enabled: bool = False
    brightness_threshold: float = 100.0
    min_blob_area_frac: float = 0.00022
    ally_min_blob_area_frac: float = 0.00027
    max_blob_area_frac: float = 0.020
    track_max_distance_frac: float = 0.115
    track_max_missing_s: float = 3.0
    min_confirmed_hits: int = 4
    max_tracks_per_team: int = 5
    trail_length: int = 60
    show_allies: bool = True
    predict_enemies_only: bool = True
    loop_demo: bool = True
    session_logging: bool = True

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        path = path or (project_root() / "config.json")
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            allowed = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in allowed})
        except Exception:
            return cls()

    def save(self, path: Path | None = None) -> None:
        path = path or (project_root() / "config.json")
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def copy(self) -> "AppConfig":
        return AppConfig(**asdict(self))

    def update_from_mapping(self, values: dict[str, Any]) -> None:
        for key, value in values.items():
            if hasattr(self, key):
                setattr(self, key, value)
