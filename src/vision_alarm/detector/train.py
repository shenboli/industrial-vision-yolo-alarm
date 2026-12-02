"""YOLOv8 road/industrial inspection training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def parse_args():
    parser = argparse.ArgumentParser(description="Train a YOLOv8 inspection detector")
    parser.add_argument("--weights", default="yolov8s.pt", help="pretrained .pt or model .yaml")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets" / "road_yolo" / "data.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--device", default="")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--optimizer", choices=["auto", "SGD", "Adam", "AdamW"], default="SGD")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--cls-pw", type=float, default=0.25, help="class weighting power (0..1)")
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--project", type=Path, default=ROOT / "runs" / "train")
    parser.add_argument("--name", default="yolov8s_960_cls025")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    if args.resume:
        YOLO(str(args.resume)).train(resume=True)
        return
    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}; run convert_dataset.py first")

    model = YOLO(args.weights)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cls_pw=args.cls_pw,
        mosaic=args.mosaic,
        close_mosaic=args.close_mosaic,
        project=str(args.project),
        name=args.name,
        amp=not args.no_amp,
    )


if __name__ == "__main__":
    main()
