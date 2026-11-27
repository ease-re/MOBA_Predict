from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from moba_vision.config import project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Manually refine the minimap wall mask")
    parser.add_argument("--base", type=Path, default=project_root() / "assets" / "hok_map_base.png")
    parser.add_argument("--mask", type=Path, default=project_root() / "models" / "hok_wall_mask.png")
    parser.add_argument("--radius", type=int, default=8)
    args = parser.parse_args()

    base = cv2.imread(str(args.base))
    if base is None:
        raise SystemExit(f"Cannot read {args.base}")
    if args.mask.exists():
        mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    else:
        mask = np.zeros(base.shape[:2], np.uint8)
    state = {"drawing": False, "value": 255, "radius": args.radius}
    window = "MOBA-Vision wall mask editor"

    def redraw() -> None:
        overlay = base.copy()
        red = np.zeros_like(overlay)
        red[:, :, 2] = 255
        alpha = (mask.astype(np.float32) / 255.0 * 0.55)[..., None]
        overlay = (overlay.astype(np.float32) * (1 - alpha) + red.astype(np.float32) * alpha).astype(np.uint8)
        cv2.putText(overlay, "LMB paint wall | RMB erase | S save | Q quit", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 245, 250), 1, cv2.LINE_AA)
        cv2.imshow(window, overlay)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drawing"], state["value"] = True, 255
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["drawing"], state["value"] = True, 0
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            state["drawing"] = False
        if state["drawing"]:
            cv2.circle(mask, (x, y), int(state["radius"]), int(state["value"]), -1)
            redraw()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    redraw()
    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            args.mask.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.mask), mask)
            print(f"saved {args.mask}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
