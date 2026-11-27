from __future__ import annotations
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from moba_vision.config import AppConfig


def load_static(root: Path) -> list[dict]:
    path = root / "models" / "hok_static_exclusions.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("objects", [])


def candidates(crop: np.ndarray, static: list[dict]) -> list[dict]:
    h, w = crop.shape[:2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    if hsv[:, :, 2].mean() < 100:
        hsv[:, :, 2] = cv2.createCLAHE(3.0, (8, 8)).apply(hsv[:, :, 2])
    masks = {
        "enemy": cv2.bitwise_or(
            cv2.inRange(hsv, (0, 150, 120), (20, 255, 255)),
            cv2.inRange(hsv, (160, 150, 120), (179, 255, 255)),
        ),
        "ally": cv2.inRange(hsv, (84, 130, 115), (128, 255, 255)),
    }
    results = []
    for team, mask in masks.items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            bx, by, bw, bh = cv2.boundingRect(contour)
            aspect = bw / max(1, bh)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0
            extent = area / max(1, bw * bh)
            if not (180 <= area <= 400 and 12 <= bw <= 30 and 12 <= bh <= 30 and 0.55 <= aspect <= 1.8 and (circularity >= 0.24 or extent >= 0.4)):
                continue
            patch = mask[by:by + bh, bx:bx + bw]
            yy, xx = np.ogrid[:bh, :bw]
            radius = min(bw, bh) / 2
            outer = (xx - bw / 2) ** 2 + (yy - bh / 2) ** 2 <= radius ** 2
            inner = (xx - bw / 2) ** 2 + (yy - bh / 2) ** 2 <= (radius * 0.55) ** 2
            ring = outer & ~inner
            ring_ratio = float(patch[ring].mean() / 255) if ring.any() else 0
            center_ratio = float(patch[inner].mean() / 255) if inner.any() else 0
            score = ring_ratio * (1 - 0.65 * center_ratio)
            cx, cy = bx + bw / 2, by + bh / 2
            if any(obj.get("team") == team and math.hypot(cx - obj["x"] * w, cy - obj["y"] * h) < 8 for obj in static):
                continue
            results.append({
                "team": team,
                "score": round(score, 4),
                "area": round(area, 1),
                "center": [round(cx, 1), round(cy, 1)],
                "bbox": [bx, by, bw, bh],
                "aspect": round(aspect, 3),
                "circularity": round(circularity, 3),
                "extent": round(extent, 3),
                "ring_ratio": round(ring_ratio, 3),
                "center_fill": round(center_ratio, 3),
            })
    return sorted(results, key=lambda item: item["score"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose circular player-icon candidates on a real minimap frame")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--time", type=float, default=455.0)
    parser.add_argument("--roi", nargs=4, type=int, default=[108, 5, 337, 337])
    parser.add_argument("--output", type=Path, default=Path("exports/ring_probe"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    cap = cv2.VideoCapture(str(args.video))
    cap.set(cv2.CAP_PROP_POS_MSEC, args.time * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Cannot read requested frame")
    x, y, w, h = args.roi
    crop = frame[y:y + h, x:x + w]
    items = candidates(crop, load_static(root))
    (args.output / "ring_candidates.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    over = cv2.resize(crop, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)
    for i, item in enumerate(items):
        bx, by, bw, bh = item["bbox"]
        cx, cy = item["center"]
        color = (80, 80, 255) if item["team"] == "enemy" else (255, 180, 60)
        cv2.rectangle(over, (bx * 3, by * 3), ((bx + bw) * 3, (by + bh) * 3), color, 2)
        cv2.putText(over, f"{'E' if item['team'] == 'enemy' else 'A'}{i + 1} {item['score']:.2f}", (bx * 3, max(16, by * 3 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.imwrite(str(args.output / "ring_candidate_diagnostic.png"), over)
    cell_w, cell_h = 260, 210
    cols = 3
    rows = max(1, (len(items) + cols - 1) // cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h + 48), (9, 14, 22))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
    small = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 12)
    draw.text((12, 12), "圆形/部分圆形候选诊断：请人工确认哪些是真正玩家英雄", font=font, fill=(230, 238, 248))
    for i, item in enumerate(items):
        bx, by, bw, bh = item["bbox"]
        pad = 5
        x1, y1 = max(0, bx - pad), max(0, by - pad)
        x2, y2 = min(w, bx + bw + pad), min(h, by + bh + pad)
        rgb = cv2.cvtColor(crop[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb).resize((140, 140), Image.Resampling.NEAREST)
        ox, oy = (i % cols) * cell_w, 48 + (i // cols) * cell_h
        sheet.paste(image, (ox + 8, oy + 8))
        draw.text((ox + 156, oy + 8), f"{item['team']} #{i + 1}", font=font, fill=(120, 210, 235))
        draw.text((ox + 156, oy + 34), f"score {item['score']:.2f}", font=small, fill=(220, 228, 240))
        draw.text((ox + 156, oy + 54), f"area {item['area']:.0f}", font=small, fill=(170, 185, 205))
        draw.text((ox + 156, oy + 74), f"circle {item['circularity']:.2f}", font=small, fill=(170, 185, 205))
        draw.text((ox + 156, oy + 94), f"extent {item['extent']:.2f}", font=small, fill=(170, 185, 205))
        draw.text((ox + 156, oy + 114), f"ring {item['ring_ratio']:.2f}", font=small, fill=(170, 185, 205))
    sheet.save(args.output / "circle_candidate_crops.jpg", quality=93)
    print(json.dumps({"items": len(items), "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
