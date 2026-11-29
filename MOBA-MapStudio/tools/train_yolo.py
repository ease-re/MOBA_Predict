from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

from moba_vision.config import project_root


def resolve_dataset_yaml(path: Path, no_val: bool = False) -> Path:
    """Write a portable source YAML with an absolute dataset root for training."""
    import yaml

    source = path.expanduser()
    if not source.is_absolute():
        source = project_root() / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {source}")

    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Dataset YAML must contain a mapping: {source}")

    configured_root = Path(str(data.get("path", source.parent)))
    roots = [configured_root] if configured_root.is_absolute() else [
        project_root() / configured_root,
        source.parent / configured_root,
        source.parent,
    ]
    train_rel = Path(str(data.get("train", "images/train")))
    dataset_root = next(
        (candidate.resolve() for candidate in roots if (candidate / train_rel).exists()),
        None,
    )
    if dataset_root is None:
        searched = ", ".join(str(candidate.resolve()) for candidate in roots)
        raise FileNotFoundError(
            f"Could not resolve training images '{train_rel}'. Checked: {searched}"
        )

    data["path"] = str(dataset_root)
    if no_val:
        # A small hand-labeled pilot set cannot support a trustworthy held-out
        # validation split. Keep Ultralytics' dataset resolver satisfied while
        # disabling validation in model.train below.
        data["val"] = data["train"]
        if data.get("test"):
            data["test"] = data["train"]
    generated_dir = project_root() / "runs" / "dataset_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)
    generated = generated_dir / f"{source.stem}_absolute.yaml"
    generated.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO26 on minimap team icons")
    parser.add_argument("--data", type=Path, default=Path("datasets/moba_players_v2.yaml"))
    default_model = project_root() / "models" / "moba_minimap.pt"
    parser.add_argument("--model", default=str(default_model) if default_model.is_file() else "yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="Use 0 for the first CUDA GPU, or cpu")
    parser.add_argument("--name", default="moba_minimap")
    parser.add_argument("--no-val", action="store_true", help="Disable validation for a small pilot dataset")
    args = parser.parse_args()

    data_yaml = resolve_dataset_yaml(args.data, no_val=args.no_val)
    model = YOLO(args.model)
    model.train(
        data=str(data_yaml),
        val=not args.no_val,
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

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"Training completed without a best checkpoint: {best}")
    target = project_root() / "models" / "moba_minimap.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        shutil.copy2(target, target.with_name("moba_minimap_previous.pt"))
    shutil.copy2(best, target)
    print(f"Copied best model to {target}")
    if target.with_name("moba_minimap_previous.pt").is_file():
        print("Previous model backup: models/moba_minimap_previous.pt")
    print("Restart MOBA Map Studio to load the updated detector weights.")


if __name__ == "__main__":
    main()
