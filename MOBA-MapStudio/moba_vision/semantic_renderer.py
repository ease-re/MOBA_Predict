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
    "self": (78, 220, 125),
}


def _font(size: int) -> ImageFont.FreeTypeFont:
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _draw_hero(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    team: str,
    track_id: int,
    scale: int,
    sprite_rgb: np.ndarray | None,
) -> None:
    cx, cy = x * scale, y * scale
    radius = max(14, int(5 * scale))
    color = TEAM_COLORS.get(team, TEAM_COLORS["ally"])
    has_sprite = sprite_rgb is not None and sprite_rgb.size > 0
    if has_sprite:
        # Keep the in-game portrait's map-relative size when drawing on the
        # supersampled vector canvas instead of shrinking every hero to a pin.
        diameter = max(2 * radius - 4, int(round(min(sprite_rgb.shape[:2]) * scale * 0.55)))
        radius = diameter // 2
        icon = Image.fromarray(sprite_rgb).convert("RGB").resize((diameter, diameter), Image.Resampling.LANCZOS)
        mask = Image.new("L", icon.size, 0)
        ImageDraw.Draw(mask).ellipse((0, 0, icon.width - 1, icon.height - 1), fill=255)
        canvas.paste(icon, (int(cx - radius + 2), int(cy - radius + 2)), mask)
    else:
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=(12, 18, 27))
        draw.ellipse((cx - radius * .43, cy - radius * .43, cx + radius * .43, cy + radius * .43), fill=color)
    if not has_sprite:
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), outline=color, width=max(2, scale // 2))


def _draw_tower(draw: ImageDraw.ImageDraw, tower: dict, scale: int) -> None:
    x, y = tower["x"] * scale, tower["y"] * scale
    color = TEAM_COLORS.get(tower.get("team", "ally"), TEAM_COLORS["ally"])
    rx, ry = max(15, 5 * scale), max(27, 9 * scale)
    draw.ellipse((x-rx-2, y-ry-2, x+rx+2, y+ry+2), fill=(12, 20, 27), outline=(232, 246, 250), width=max(2, scale // 2))
    draw.polygon([(x, y-ry), (x+rx, y-ry//2), (x+rx-1, y+ry//2), (x, y+ry), (x-rx+1, y+ry//2), (x-rx, y-ry//2)], fill=(20, 31, 39), outline=color)
    draw.ellipse((x-rx//2, y-ry//2, x+rx//2, y), fill=color, outline=(240, 248, 250), width=max(1, scale // 3))
    draw.line((x, y, x, y+ry//2), fill=(240, 248, 250), width=max(1, scale // 3))


def _draw_objective(draw: ImageDraw.ImageDraw, item: dict, scale: int) -> None:
    x, y = item["x"] * scale, item["y"] * scale
    color = (247, 210, 105) if "1" in item.get("label", "") else (212, 157, 255)
    radius = max(38, 15 * scale)
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(19, 30, 38), outline=color, width=max(2, scale // 2))
    draw.polygon([(x, y-radius+3), (x+radius//3, y-radius//2), (x+radius//2, y-radius//5), (x+radius//4, y+radius//3), (x, y+radius-3), (x-radius//3, y+radius//3), (x-radius//2, y-radius//5), (x-radius//3, y-radius//2)], fill=(38, 53, 58), outline=color)
    draw.ellipse((x-radius//5, y-radius//6, x+radius//5, y+radius//6), fill=color)


def _paste_sprite(overlay: Image.Image, item: dict, scale: int, default_size: tuple[int, int]) -> bool:
    sprite = item.get("sprite_rgba")
    if not isinstance(sprite, np.ndarray) or sprite.size == 0:
        return False
    height, width = sprite.shape[:2]
    out_w = max(4, int(round(float(item.get("render_w", default_size[0])) * scale)))
    out_h = max(4, int(round(float(item.get("render_h", default_size[1])) * scale)))
    icon = Image.fromarray(sprite, "RGBA").resize((out_w, out_h), Image.Resampling.LANCZOS)
    x = int(round(float(item["x"]) * scale - out_w / 2))
    y = int(round(float(item["y"]) * scale - out_h / 2))
    overlay.alpha_composite(icon, (x, y))
    return True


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
        hero_sprites: dict[int, np.ndarray] | None = None,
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
        for track in tracks:
            _draw_hero(
                overlay,
                draw,
                float(getattr(track, "x", 0.0)),
                float(getattr(track, "y", 0.0)),
                str(getattr(track, "team", "ally")),
                int(getattr(track, "track_id", 0)),
                self.scale,
                (hero_sprites or {}).get(int(getattr(track, "track_id", -1))),
            )

        dynamic = dynamic or {}
        for tower in dynamic.get("towers", []):
            if not _paste_sprite(overlay, tower, self.scale, (12, 24)):
                _draw_tower(draw, tower, self.scale)
        for item in dynamic.get("objectives", []):
            if not _paste_sprite(overlay, item, self.scale, (30, 30)):
                _draw_objective(draw, item, self.scale)
        for key, color in (("enemy_minions", (242, 74, 90)), ("ally_minions", (62, 154, 255))):
            for item in dynamic.get(key, []):
                if _paste_sprite(overlay, item, self.scale, (7, 7)):
                    continue
                x, y = item["x"] * self.scale, item["y"] * self.scale
                radius = max(4, 2 * self.scale)
                draw.polygon([(x, y-radius), (x+radius, y), (x, y+radius), (x-radius, y)], fill=color, outline=(240, 245, 250), width=1)
        for item in dynamic.get("jungle_monsters", []):
            if _paste_sprite(overlay, item, self.scale, (10, 10)):
                continue
            x, y = item["x"] * self.scale, item["y"] * self.scale
            radius = max(5, 2 * self.scale)
            draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=(240, 190, 35), outline=(255, 245, 190), width=1)
        for item in dynamic.get("buffs", []):
            if _paste_sprite(overlay, item, self.scale, (18, 18)):
                continue
            x, y = item["x"] * self.scale, item["y"] * self.scale
            size = max(10, 5 * self.scale)
            draw.polygon([(x-size, y-size), (x+size, y-size), (x, y+size)], fill=(67, 57, 15), outline=(255, 215, 40), width=2)

        return Image.alpha_composite(image, overlay).convert("RGB")
