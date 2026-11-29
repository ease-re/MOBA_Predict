from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference" / "map_presence_template.png"
ELEMENTS = ROOT / "assets" / "map_data" / "static_objects.json"
OUTPUT = ROOT / "assets" / "vector" / "king_honor_minimap.svg"


def path_for_mask(mask: np.ndarray, color: tuple[int, int, int]) -> str:
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=2,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    mask = cv2.GaussianBlur(mask, (0, 0), 1.45)
    _, mask = cv2.threshold(mask, 128, 255, cv2.THRESH_BINARY)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    parts: list[str] = []
    for contour in contours:
        if abs(cv2.contourArea(contour)) < 220:
            continue
        contour = cv2.approxPolyDP(contour, 3.0, True).reshape(-1, 2)
        if len(contour) < 3:
            continue
        points = [(float(x), float(y)) for x, y in contour]
        midpoints = [
            ((points[index][0] + points[(index + 1) % len(points)][0]) / 2.0,
             (points[index][1] + points[(index + 1) % len(points)][1]) / 2.0)
            for index in range(len(points))
        ]
        commands = [f"M{midpoints[-1][0]:.1f},{midpoints[-1][1]:.1f}"]
        for index, point in enumerate(points):
            next_mid = midpoints[index]
            commands.append(f"Q{point[0]:.1f},{point[1]:.1f} {next_mid[0]:.1f},{next_mid[1]:.1f}")
        parts.append(" ".join(commands) + " Z")
    rgb = tuple(reversed(color))
    fill = "#%02x%02x%02x" % rgb
    d = "".join(parts)
    return f'<path d="{d}" fill="{fill}" fill-rule="evenodd"/>'


def main() -> None:
    cv2.setRNGSeed(17)
    image = cv2.imread(str(REFERENCE))
    if image is None:
        raise FileNotFoundError(REFERENCE)
    height, width = image.shape[:2]
    elements = json.loads(ELEMENTS.read_text(encoding="utf-8"))

    # Remove only movable/map-state symbols and the player portrait from the
    # tracing canvas. Their coordinates/art are supplied by separate layers.
    remove = np.zeros((height, width), dtype=np.uint8)
    for tower in elements.get("towers", []):
        center = (round(tower["x"]), round(tower["y"]))
        axes = (max(5, round(tower.get("w", 16) * 0.7)), max(7, round(tower.get("h", 24) * 0.7)))
        cv2.ellipse(remove, center, axes, 0, 0, 360, 255, -1)
    for camp in elements.get("neutral_objectives", []):
        cv2.circle(remove, (round(camp["x"]), round(camp["y"])), 26, 255, -1)
    # Remove the persistent player portrait and the coloured bottom UI strip.
    # These are outside the battlefield and otherwise turn into ragged patches.
    cv2.rectangle(remove, (0, height - 59), (48, height - 1), 255, -1)
    cv2.rectangle(remove, (46, height - 12), (width - 1, height - 1), 255, -1)
    traced = cv2.inpaint(image, remove, 11, cv2.INPAINT_NS)
    traced = cv2.GaussianBlur(traced, (19, 19), 4.0)

    valid = np.zeros((height, width), dtype=np.uint8)
    valid[14:height - 16, 14:width - 14] = 255
    samples = traced[valid > 0].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 55, 0.2)
    _, labels, centers = cv2.kmeans(samples, 7, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    label_map = np.full((height, width), -1, dtype=np.int16)
    label_map[valid > 0] = labels[:, 0]
    background = centers[int(np.bincount(labels[:, 0]).argmax())].astype(np.uint8)
    background_rgb = tuple(reversed(background.tolist()))

    layers: list[str] = []
    order = sorted(range(len(centers)), key=lambda index: float(centers[index].mean()))
    for index in order:
        center_bgr = centers[index]
        region = ((label_map == index) & (valid > 0)).astype(np.uint8) * 255
        # Replace warm edge/player-frame colours with a neutral slate fill; the
        # region itself is retained so the vector surface has no holes.
        render_color = (86, 73, 61) if float(center_bgr[2] - center_bgr[0]) > 3.0 else center_bgr
        layers.append(path_for_mask(region, tuple(int(c) for c in render_color)))

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="王者峡谷小地图矢量重建">
<defs><clipPath id="arena"><path d="M25 14H337Q347 14 347 25V325Q347 337 336 337H25Q14 337 14 325V26Q14 14 25 14Z"/></clipPath></defs>
<rect width="{width}" height="{height}" rx="16" fill="#{background_rgb[0]:02x}{background_rgb[1]:02x}{background_rgb[2]:02x}"/>
<g clip-path="url(#arena)">{''.join(layers)}</g>
<path d="M18 7H344Q355 7 355 19V328Q355 343 342 343H19Q7 343 7 331V20Q7 7 18 7Z" fill="none" stroke="#26313b" stroke-width="3"/>
</svg>'''
    OUTPUT.write_text(svg, encoding="utf-8")
    print(f"Wrote vector map: {OUTPUT} ({len(svg):,} chars)")


if __name__ == "__main__":
    main()
