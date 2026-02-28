"""
evaluate.py — Evaluate a trained YOLO model on its test set.
=============================================================

Usage:
    python evaluate.py --domain bone
    python evaluate.py --domain brain
    python evaluate.py --domain skin

Prints metrics (mAP / accuracy) and saves results under runs/<domain>/.
"""

import argparse
import os
import sys

from ultralytics import YOLO
from config import DATASETS, TRAIN_DEFAULTS


def find_best_model(domain: str) -> str:
    task = DATASETS[domain]["task"]
    task_name = "detect" if task == "detect" else "classify"
    candidates = [
        os.path.join(TRAIN_DEFAULTS["project"], domain, task_name, "weights", "best.pt"),
        os.path.join(TRAIN_DEFAULTS["project"], domain, task_name, "weights", "last.pt"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return ""


def main():
    p = argparse.ArgumentParser(description="Evaluate trained YOLO model")
    p.add_argument("--domain", required=True, choices=["bone", "brain", "skin"])
    p.add_argument("--model",  default=None)
    p.add_argument("--batch",  type=int, default=16)
    p.add_argument("--imgsz",  type=int, default=None)
    args = p.parse_args()

    domain = args.domain
    cfg = DATASETS[domain]

    model_path = args.model or find_best_model(domain)
    if not model_path or not os.path.isfile(model_path):
        sys.exit(f"[ERROR] No trained model found for '{domain}'. Train first.")

    print(f"[INFO] Evaluating domain '{domain}' with {model_path}")

    model = YOLO(model_path)

    if cfg["task"] == "detect":
        imgsz = args.imgsz or 640
        metrics = model.val(
            data=cfg["data_yaml"],
            split="test",
            imgsz=imgsz,
            batch=args.batch,
            project=os.path.join(TRAIN_DEFAULTS["project"], domain),
            name="eval",
            exist_ok=True,
        )
        print(f"\n[RESULTS] mAP50    : {metrics.box.map50:.4f}")
        print(f"[RESULTS] mAP50-95 : {metrics.box.map:.4f}")

    else:  # classify
        imgsz = args.imgsz or 224
        metrics = model.val(
            data=cfg["data_dir"],
            split="test",
            imgsz=imgsz,
            batch=args.batch,
            project=os.path.join(TRAIN_DEFAULTS["project"], domain),
            name="eval",
            exist_ok=True,
        )
        print(f"\n[RESULTS] Top-1 Accuracy : {metrics.top1:.4f}")
        print(f"[RESULTS] Top-5 Accuracy : {metrics.top5:.4f}")

    print(f"\n[DONE] Evaluation results saved under runs/{domain}/eval/")


if __name__ == "__main__":
    main()
