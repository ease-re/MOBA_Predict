from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from moba_vision.config import project_root


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on minimap hero icons")
    parser.add_argument("--data", type=Path, default=project_root() / "datasets" / "moba.yaml")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="moba_minimap")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(project_root() / "runs"),
        name=args.name,
        pretrained=True,
        patience=15,
        cache=False,
        workers=0,
        close_mosaic=5,
    )
    candidates = sorted(
        (project_root() / "runs").glob(f"{args.name}*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    best = next((path / "weights" / "best.pt" for path in candidates if (path / "weights" / "best.pt").exists()), None)
    target = project_root() / "models" / "moba_minimap.pt"
    if best is not None:
        import shutil
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best, target)
        print(f"copied best model to {target}")


if __name__ == "__main__":
    main()
