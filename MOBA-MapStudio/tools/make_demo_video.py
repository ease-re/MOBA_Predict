from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


WIDTH, HEIGHT = 1280, 720
FPS = 30
DURATION_S = 24.0
MAP_X, MAP_Y, MAP_SIZE = 30, 70, 280
MAP_RECT = (MAP_X, MAP_Y, MAP_SIZE, MAP_SIZE)
OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "demo_hok.mp4"


def rounded_rect(img, x1, y1, x2, y2, radius, color, thickness=-1):
    radius = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x1 + radius, y1 + radius), radius, color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x2 - radius, y1 + radius), radius, color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x1 + radius, y2 - radius), radius, color, thickness, cv2.LINE_AA)
    cv2.circle(img, (x2 - radius, y2 - radius), radius, color, thickness, cv2.LINE_AA)


def make_background(t: float) -> np.ndarray:
    y = np.linspace(0, 1, HEIGHT, dtype=np.float32)[:, None, None]
    top = np.array([25, 18, 16], dtype=np.float32)[None, None, :]
    bottom = np.array([7, 9, 14], dtype=np.float32)[None, None, :]
    bg = (top * (1 - y) + bottom * y) * np.ones((1, WIDTH, 1), dtype=np.float32)
    img = bg.astype(np.uint8)
    cv2.ellipse(img, (1000, 90), (450, 260), 0, 0, 360, (34, 22, 18), -1, cv2.LINE_AA)
    cv2.ellipse(img, (360, 680), (620, 240), 0, 0, 360, (13, 28, 27), -1, cv2.LINE_AA)
    return img


def map_position(local: tuple[float, float]) -> tuple[int, int]:
    return int(MAP_X + local[0]), int(MAP_Y + local[1])


def draw_minimap(img: np.ndarray) -> np.ndarray:
    x1, y1 = MAP_X, MAP_Y
    x2, y2 = MAP_X + MAP_SIZE, MAP_Y + MAP_SIZE
    rounded_rect(img, x1 - 8, y1 - 8, x2 + 8, y2 + 8, 18, (18, 24, 31))
    rounded_rect(img, x1, y1, x2, y2, 12, (35, 48, 44))
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), (39, 62, 50), -1)
    cv2.ellipse(overlay, (x1 + MAP_SIZE // 2, y1 + MAP_SIZE // 2), (142, 62), -31, 0, 360, (37, 66, 67), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    # Lanes and river.
    cv2.line(img, (x1 + 38, y1 + 38), (x2 - 38, y2 - 38), (110, 103, 75), 8, cv2.LINE_AA)
    cv2.line(img, (x1 + 38, y2 - 38), (x2 - 38, y1 + 38), (110, 103, 75), 8, cv2.LINE_AA)
    cv2.line(img, (x1 + 38, y1 + 52), (x2 - 52, y1 + 52), (95, 88, 67), 5, cv2.LINE_AA)
    cv2.line(img, (x1 + 52, y2 - 38), (x2 - 38, y2 - 52), (95, 88, 67), 5, cv2.LINE_AA)
    cv2.line(img, (x1 + 52, y1 + 38), (x1 + 52, y2 - 52), (95, 88, 67), 5, cv2.LINE_AA)
    cv2.line(img, (x2 - 38, y1 + 52), (x2 - 52, y2 - 38), (95, 88, 67), 5, cv2.LINE_AA)
    river = np.array([[x1 + 18, y1 + 150], [x1 + 85, y1 + 105], [x1 + 172, y1 + 18], [x1 + 202, y1 + 24], [x1 + 115, y1 + 168], [x1 + 30, y1 + 210]], np.int32)
    cv2.fillPoly(img, [river], (83, 66, 42))

    for cx, cy, r in [(75, 90, 17), (205, 72, 18), (72, 208, 16), (215, 194, 18), (138, 140, 13)]:
        cv2.circle(img, (x1 + cx, y1 + cy), r, (34, 77, 45), -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + cx, y1 + cy), r, (53, 96, 55), 2, cv2.LINE_AA)

    # Neutral objectives, low saturation so they are not mistaken for team icons.
    for cx, cy in [(140, 72), (140, 208), (103, 167), (176, 112)]:
        cv2.circle(img, (x1 + cx, y1 + cy), 7, (50, 95, 130), 1, cv2.LINE_AA)
        cv2.circle(img, (x1 + cx, y1 + cy), 2, (55, 110, 150), -1, cv2.LINE_AA)

    # Towers, drawn in low-saturation team colors.
    for cx, cy, team in [(43, 43, "enemy"), (237, 237, "enemy"), (237, 43, "ally"), (43, 237, "ally")]:
        color = (46, 52, 110) if team == "enemy" else (115, 74, 45)
        cv2.circle(img, (x1 + cx, y1 + cy), 6, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + cx, y1 + cy), 9, color, 1, cv2.LINE_AA)
    return img


def draw_hero_icon(img: np.ndarray, pos: tuple[float, float], team: str, label: str, alpha: float = 1.0) -> None:
    x, y = map_position(pos)
    if team == "enemy":
        color = (44, 54, 255)
        inner = (25, 25, 86)
    else:
        color = (255, 170, 56)
        inner = (82, 43, 24)
    overlay = img.copy()
    cv2.circle(overlay, (x + 2, y + 2), 8, (5, 8, 10), -1, cv2.LINE_AA)
    cv2.circle(overlay, (x, y), 8, (230, 235, 238), -1, cv2.LINE_AA)
    cv2.circle(overlay, (x, y), 7, color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x, y), 4, inner, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x, y), 2, (235, 240, 235), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if label:
        cv2.putText(img, label, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (220, 225, 230), 1, cv2.LINE_AA)


def enemy_positions(t: float) -> dict[int, tuple[float, float]]:
    return {
        1: (35 + (t % 16.0) * 8.0, 55 + 28 * math.sin(t * 0.7)),
        2: (235 - ((t + 4) % 17.0) * 7.2, 210 + 18 * math.sin(t * 0.72 + 1.3)),
        3: (95 + 62 * math.sin(t * 0.48), 112 + 54 * math.sin(t * 0.72 + 0.6)),
        4: (154 + 35 * math.cos(t * 0.62 + 0.7), 160 + 55 * math.sin(t * 0.55 + 1.9)),
        5: (220 - ((t + 2) % 19.0) * 6.4, 80 + 35 * math.cos(t * 0.48)),
    }


def ally_positions(t: float) -> dict[int, tuple[float, float]]:
    return {
        1: (40 + (t % 18.0) * 6.7, 225 + 16 * math.sin(t * 0.55)),
        2: (235 - (t % 18.0) * 6.4, 48 + 20 * math.sin(t * 0.68)),
        3: (128 + 38 * math.sin(t * 0.33), 92 + 28 * math.cos(t * 0.47)),
        4: (155 + 50 * math.sin(t * 0.44 + 1.0), 180 + 28 * math.cos(t * 0.6)),
        5: (58 + 25 * math.sin(t * 0.91), 142 + 45 * math.cos(t * 0.53)),
    }


def is_enemy_visible(track_id: int, t: float) -> bool:
    cycle = t % 18.0
    if track_id == 1:
        return not (6.0 <= cycle <= 9.5)
    if track_id == 3:
        return not (12.0 <= cycle <= 16.0)
    if track_id == 5:
        return not (3.0 <= cycle <= 5.2)
    return True


def draw_hud(img: np.ndarray, t: float) -> None:
    rounded_rect(img, 500, 16, 780, 60, 16, (13, 17, 24))
    cv2.putText(img, f"{int(8 + t // 60):02d}:{int(t % 60):02d}", (600, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (238, 243, 250), 2, cv2.LINE_AA)
    cv2.putText(img, "12", (531, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 178, 72), 2, cv2.LINE_AA)
    cv2.putText(img, "9", (742, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (92, 92, 255), 2, cv2.LINE_AA)
    cv2.putText(img, "SYNTHETIC HOK-STYLE DEMO", (1040, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (115, 130, 150), 1, cv2.LINE_AA)
    cv2.putText(img, "NO GAME MEMORY / PIXELS ONLY", (1017, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (60, 205, 255), 1, cv2.LINE_AA)

    # A simple HUD to make the demo visually representative.
    rounded_rect(img, 432, 636, 848, 704, 24, (12, 15, 22))
    for i in range(3):
        cx = 484 + i * 70
        cv2.circle(img, (cx, 670), 22, (37, 47, 61), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, 670), 18, (60, 78, 96), 2, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (cx - 5, 677), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (205, 215, 225), 1, cv2.LINE_AA)
    for i in range(3):
        cx = 700 + i * 44
        cv2.circle(img, (cx, 675), 16, (45, 54, 68), -1, cv2.LINE_AA)
    rounded_rect(img, 1100, 620, 1255, 704, 18, (14, 18, 25))
    cv2.putText(img, "HP", (1118, 648), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 166, 184), 1, cv2.LINE_AA)
    cv2.rectangle(img, (1118, 658), (1236, 672), (45, 54, 66), -1, cv2.LINE_AA)
    cv2.rectangle(img, (1118, 658), (1204, 672), (75, 200, 110), -1, cv2.LINE_AA)
    cv2.putText(img, "MANA", (1118, 694), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 166, 184), 1, cv2.LINE_AA)


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUTPUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("Could not create demo video")
    frames = int(FPS * DURATION_S)
    for i in range(frames):
        t = i / FPS
        img = make_background(t)
        img = draw_minimap(img)
        for track_id, pos in ally_positions(t).items():
            draw_hero_icon(img, pos, "ally", f"A{track_id}")
        for track_id, pos in enemy_positions(t).items():
            if is_enemy_visible(track_id, t):
                draw_hero_icon(img, pos, "enemy", f"E{track_id}")
        draw_hud(img, t)
        if i < 4:
            cv2.imwrite(str(OUTPUT.parent / f"demo_frame_{i}.png"), img)
        writer.write(img)
    writer.release()
    print(f"wrote {OUTPUT} ({frames} frames)")


if __name__ == "__main__":
    main()
