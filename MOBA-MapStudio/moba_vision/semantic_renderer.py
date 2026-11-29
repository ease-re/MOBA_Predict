from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtGui import QImage, QPainter
from PyQt6.QtSvg import QSvgRenderer

from .config import project_root


TEAM_COLORS = {
    "enemy": (244, 78, 94),
    "ally": (64, 157, 255),
    "self": (64, 157, 255),
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_hero(
    overlay: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    team: str,
    scale: int,
    hero_icon_rgb: np.ndarray | None,
    state: str = "visible",
    is_recalling: bool = False,
) -> None:
    cx, cy = x * scale, y * scale
    radius = max(30, int(12 * scale))
    color = TEAM_COLORS.get(team, TEAM_COLORS["ally"])
    alpha = 255 if state in {"visible", "coasting"} else 0
    color_rgba = (*color, alpha)
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(10, 15, 22, alpha))
    has_icon = hero_icon_rgb is not None and hero_icon_rgb.size > 0
    if has_icon:
        diameter = max(18, 2 * radius - max(10, scale * 3))
        icon = Image.fromarray(hero_icon_rgb).convert("RGB").resize((diameter, diameter), Image.Resampling.LANCZOS)
        mask = Image.new("L", icon.size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, icon.width - 1, icon.height - 1), fill=255)
        overlay.paste(icon, (int(cx - diameter / 2), int(cy - diameter / 2)), mask)
    else:
        # Keep a readable hero silhouette while identity is still uncertain.
        head_r = max(4, int(radius * 0.30))
        draw.ellipse((cx - head_r, cy - radius * 0.57, cx + head_r, cy - radius * 0.57 + head_r * 2), fill=(172, 187, 202, alpha))
        shoulders = [
            (cx - radius * 0.62, cy + radius * 0.60),
            (cx - radius * 0.50, cy + radius * 0.08),
            (cx - radius * 0.18, cy - radius * 0.05),
            (cx + radius * 0.18, cy - radius * 0.05),
            (cx + radius * 0.50, cy + radius * 0.08),
            (cx + radius * 0.62, cy + radius * 0.60),
        ]
        draw.polygon(shoulders, fill=(74, 91, 111, alpha))
    # The team outline is drawn last so it stays crisp around the official face.
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        outline=(10, 15, 22, 255),
        width=max(3, scale),
    )
    draw.ellipse(
        (cx - radius + 2, cy - radius + 2, cx + radius - 2, cy + radius - 2),
        outline=color_rgba,
        width=max(3, scale),
    )
    if state not in {"visible", "coasting"}:
        outer = radius + max(7, scale * 2)
        for segment in range(12):
            if segment % 2:
                continue
            start = segment * 30
            draw.arc((cx - outer, cy - outer, cx + outer, cy + outer), start, start + 18, fill=color_rgba, width=max(2, scale))
    if is_recalling:
        outer = radius + max(12, scale * 3)
        draw.ellipse((cx - outer, cy - outer, cx + outer, cy + outer), outline=(255, 216, 92, 245), width=max(3, scale * 2))


def _draw_minion(draw: ImageDraw.ImageDraw, item: dict, color: tuple[int, int, int], scale: int) -> None:
    cx, cy = item['x'] * scale, item['y'] * scale
    radius = max(9, 3 * scale)
    draw.ellipse(
        (cx - radius, cy - radius, cx + radius, cy + radius),
        fill=(9, 15, 22, 255),
        outline=(235, 242, 250, 255),
        width=max(2, scale),
    )
    draw.ellipse(
        (cx - radius + 2, cy - radius + 2, cx + radius - 2, cy + radius - 2),
        fill=(*color, 255),
    )
    draw.ellipse(
        (cx - max(2, scale), cy - max(2, scale), cx + max(2, scale), cy + max(2, scale)),
        fill=(245, 249, 255, 255),
    )


def _draw_tower(draw: ImageDraw.ImageDraw, tower: dict, scale: int) -> None:
    x, y = tower["x"] * scale, tower["y"] * scale
    color = TEAM_COLORS.get(tower.get("team", "ally"), TEAM_COLORS["ally"])
    if tower.get("state") != "visible":
        color = (141, 157, 174)
    rx, ry = max(24, 8 * scale), max(38, 13 * scale)
    silhouette = [(x, y-ry), (x+rx*.62, y-ry*.58), (x+rx*.52, y+ry*.38), (x, y+ry), (x-rx*.52, y+ry*.38), (x-rx*.62, y-ry*.58)]
    draw.polygon([(px+2, py+3) for px, py in silhouette], fill=(11, 18, 25))
    draw.polygon(silhouette, fill=(24, 35, 45), outline=(*color, 255))
    draw.rounded_rectangle((x-rx*.28, y-ry*.18, x+rx*.28, y+ry*.54), radius=max(3, scale), fill=(*color, 255))
    gem_r = max(5, int(rx*.42))
    draw.ellipse((x-gem_r, y-ry*.68-gem_r, x+gem_r, y-ry*.68+gem_r), fill=(*color, 255), outline=(235, 245, 250, 255), width=max(2, scale//2))
    draw.ellipse((x-gem_r*.35, y-ry*.68-gem_r*.35, x+gem_r*.35, y-ry*.68+gem_r*.35), fill=(239, 247, 250, 255))


def _draw_objective(draw: ImageDraw.ImageDraw, item: dict, scale: int) -> None:
    x, y = item["x"] * scale, item["y"] * scale
    primary = "1" in item.get("label", "")
    color = (250, 195, 75) if primary else (195, 145, 242)
    shade = (67, 53, 31) if primary else (53, 41, 70)
    radius = max(66, 22 * scale)
    # Side-facing dragon/boss silhouette, drawn as editable vector geometry.
    # The gold and violet camps face toward the river from opposite directions.
    direction = 1 if primary else -1
    def mirror(points):
        return [(x + direction * px * radius, y + py * radius) for px, py in points]
    head = [
        (-.65, -.36), (-.48, -.70), (-.18, -.62), (.04, -.48),
        (.38, -.46), (.55, -.25), (.82, -.12), (.98, .02),
        (.70, .19), (.48, .24), (.36, .51), (.04, .48),
        (-.17, .66), (-.47, .49), (-.69, .23), (-.48, .04),
    ]
    draw.polygon(mirror(head), fill=shade, outline=(*color, 255))
    draw.polygon(mirror([(-.49, -.48), (-.79, -1.0), (-.13, -.66)]), fill=(*color, 255))
    draw.polygon(mirror([(-.05, -.48), (.23, -.94), (.35, -.37)]), fill=(*color, 255))
    draw.polygon(mirror([(.39, -.20), (.73, -.48), (.60, -.08)]), fill=(*color, 255))
    eye_x, eye_y = x + direction * radius * .34, y - radius * .22
    eye_r = max(5, int(radius * .085))
    draw.ellipse((eye_x-eye_r, eye_y-eye_r, eye_x+eye_r, eye_y+eye_r), fill=(255, 239, 181, 255))
    jaw = mirror([(-.37, .20), (.20, .34), (.53, .20), (.36, .45), (-.03, .50)])
    draw.line(jaw, fill=(*color, 255), width=max(3, scale), joint="curve")


class SemanticMapRenderer:
    """Render the editable SVG map master and overlay objects from this frame."""

    def __init__(self, width: int = 1086, height: int = 1065):
        self.root = project_root()
        self.vector_path = self.root / "assets" / "vector" / "king_honor_minimap.svg"
        self.width = width
        self.height = height
        self.scale = max(1, int(round(width / 362.0)))
        if not self.vector_path.exists():
            raise FileNotFoundError(f"Vector map master is missing: {self.vector_path}")
        renderer = QSvgRenderer(str(self.vector_path))
        if not renderer.isValid():
            raise ValueError(f"Invalid SVG map master: {self.vector_path}")
        image = QImage(width, height, QImage.Format.Format_RGBA8888)
        image.fill(0)
        painter = QPainter(image)
        renderer.render(painter)
        painter.end()
        bits = image.bits()
        bits.setsize(image.sizeInBytes())
        pixels = np.frombuffer(bits, dtype=np.uint8).reshape(height, width, 4).copy()
        self.base = Image.fromarray(pixels, "RGBA")

    def render(
        self,
        tracks: list,
        dynamic: dict | None = None,
        label: str = "LIVE",
        map_visible: bool = True,
        assignment_time: str | None = None,
    ) -> Image.Image:
        if not map_visible:
            image = Image.new("RGB", (self.width, self.height), (8, 12, 19))
            draw = ImageDraw.Draw(image)
            draw.text((24, 24), "未检测到王者荣耀小地图", font=_font(24), fill=(210, 220, 232))
            draw.text((24, 62), "请进入对局并确认左上角小地图 ROI 已标定", font=_font(16), fill=(122, 145, 169))
            return image

        image = self.base.copy()
        overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        dynamic = dynamic or {}
        for tower in dynamic.get("towers", []):
            _draw_tower(draw, tower, self.scale)
        for item in dynamic.get("objectives", []):
            _draw_objective(draw, item, self.scale)
        for key, color in (("enemy_minions", (242, 74, 90)), ("ally_minions", (62, 154, 255))):
            for item in dynamic.get(key, []):
                _draw_minion(draw, item, color, self.scale)
        for item in dynamic.get("jungle_monsters", []):
            x, y = item["x"] * self.scale, item["y"] * self.scale
            radius = max(5, 2 * self.scale)
            if item.get("state") == "occluded":
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(31, 32, 36, 255), outline=(240, 190, 35, 230), width=max(2, self.scale))
            else:
                draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(240, 190, 35, 255), outline=(255, 245, 190, 255), width=1)
        for item in dynamic.get("buffs", []):
            x, y = item["x"] * self.scale, item["y"] * self.scale
            size = max(10, 5 * self.scale)
            # All neutral camp markers, including either Buff, use the same
            # yellow semantic color. The silhouette still distinguishes Buff.
            color = (240, 190, 35, 255)
            if item.get("state") == "occluded":
                draw.polygon([(x-size, y-size), (x+size, y-size), (x, y+size)], fill=(28, 34, 42, 255), outline=color, width=max(2, self.scale))
            else:
                draw.polygon([(x-size, y-size), (x+size, y-size), (x, y+size)], fill=color)

        # Heroes are painted last so a hero standing on a tower or camp remains
        # visible while both map entities keep their own state.
        for track in tracks:
            _draw_hero(
                overlay,
                draw,
                float(getattr(track, "x", 0.0)),
                float(getattr(track, "y", 0.0)),
                str(getattr(track, "team", "ally")),
                self.scale,
                None,
                str(getattr(track, "state", "visible")),
                bool(getattr(track, "is_recalling", False)),
            )

        return Image.alpha_composite(image, overlay).convert("RGB")
