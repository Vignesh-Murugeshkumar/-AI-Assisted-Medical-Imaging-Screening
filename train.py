"""
train.py — Unified YOLO training script for all three medical domains.
======================================================================

Usage:
    python train.py --domain bone    [--epochs 50] [--batch 16] [--imgsz 640]
    python train.py --domain brain   [--epochs 50] [--batch 16] [--imgsz 640]
    python train.py --domain skin    [--epochs 50] [--batch 16] [--imgsz 224]

Requires:  pip install ultralytics
"""

import argparse
import os
import sys

from ultralytics import YOLO
from config import DATASETS, TRAIN_DEFAULTS


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO model on medical imaging data")
    p.add_argument("--domain", required=True, choices=["bone", "brain", "skin"],
                   help="Which medical domain to train")
    p.add_argument("--model", default=None,
                   help="Base model (default: yolov8n.pt for detect, yolov8n-cls.pt for classify)")
    p.add_argument("--epochs", type=int, default=TRAIN_DEFAULTS["epochs"])
    p.add_argument("--batch",  type=int, default=TRAIN_DEFAULTS["batch"])
    p.add_argument("--imgsz",  type=int, default=None,
                   help="Image size (default: 640 for detect, 224 for classify)")
    p.add_argument("--device", default=TRAIN_DEFAULTS["device"],
                   help="Device: 'cpu' (default)")
    p.add_argument("--patience", type=int, default=TRAIN_DEFAULTS["patience"])
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    return p.parse_args()


def train_detect(domain: str, args):
    """Train a YOLOv8 detection model (bone / brain)."""
    cfg = DATASETS[domain]
    data_yaml = cfg["data_yaml"]

    if not os.path.isfile(data_yaml):
        sys.exit(f"[ERROR] data.yaml not found: {data_yaml}")

    base_model = args.model or "yolov8n.pt"
    imgsz = args.imgsz or 640

    print(f"\n{'='*60}")
    print(f"  Training YOLO Detection — Domain: {domain.upper()}")
    print(f"  Model : {base_model}")
    print(f"  Data  : {data_yaml}")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch}  ImgSz: {imgsz}")
    print(f"{'='*60}\n")

    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device if args.device else None,
        project=os.path.join(TRAIN_DEFAULTS["project"], domain),
        name="detect",
        exist_ok=True,
        resume=args.resume,
        verbose=True,
    )
    return results


def train_classify(domain: str, args):
    """Train a YOLOv8 classification model (skin)."""
    cfg = DATASETS[domain]
    data_dir = cfg["data_dir"]

    # Verify split folders exist
    for split in ["train", "val", "test"]:
        split_path = os.path.join(data_dir, split)
        if not os.path.isdir(split_path):
            # Try uppercase
            upper_path = os.path.join(data_dir, split.capitalize())
            if os.path.isdir(upper_path):
                print(f"[WARN] Found '{split.capitalize()}' but not '{split}'.")
                print(f"       Run  python prepare_skin_dataset.py  first.")
            sys.exit(
                f"[ERROR] Missing '{split}/' folder in {data_dir}\n"
                f"        Run:  python prepare_skin_dataset.py"
            )

    base_model = args.model or "yolov8n-cls.pt"
    imgsz = args.imgsz or 224

    print(f"\n{'='*60}")
    print(f"  Training YOLO Classification — Domain: {domain.upper()}")
    print(f"  Model : {base_model}")
    print(f"  Data  : {data_dir}")
    print(f"  Epochs: {args.epochs}  Batch: {args.batch}  ImgSz: {imgsz}")
    print(f"{'='*60}\n")

    model = YOLO(base_model)
    results = model.train(
        data=data_dir,
        epochs=args.epochs,
        imgsz=imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device if args.device else None,
        project=os.path.join(TRAIN_DEFAULTS["project"], domain),
        name="classify",
        exist_ok=True,
        resume=args.resume,
        verbose=True,
    )
    return results


def main():
    args = parse_args()
    cfg = DATASETS[args.domain]

    if cfg["task"] == "detect":
        train_detect(args.domain, args)
    elif cfg["task"] == "classify":
        train_classify(args.domain, args)
    else:
        sys.exit(f"[ERROR] Unknown task: {cfg['task']}")

    print(f"\n[DONE] Training complete for domain '{args.domain}'.")
    print(f"       Model saved under: {TRAIN_DEFAULTS['project']}/{args.domain}/")


if __name__ == "__main__":
    main()
