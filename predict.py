"""
predict.py — YOLO detection + CLIP explanation → Medical Screening Report.
==========================================================================

Architecture:
  ┌─────────┐    detect / classify    ┌──────────────┐
  │  Image  │ ──────────────────────► │  YOLO Model  │ → class + confidence + bbox
  └─────────┘                         └──────────────┘
       │                                      │
       │  crop detected region                │
       ▼                                      ▼
  ┌──────────────┐    explain          ┌──────────────────┐
  │  CLIP Model  │ ◄──────────────── │  YOLO Prediction  │
  └──────────────┘                     └──────────────────┘
       │
       ▼
  Verification + Natural Language Explanation
       │
       ▼
  ┌────────────────────────────────────────────┐
  │  Structured Report (English + Tamil)       │
  └────────────────────────────────────────────┘

Usage:
    python predict.py --domain bone  --image path/to/xray.jpg
    python predict.py --domain brain --image path/to/mri.jpg
    python predict.py --domain skin  --image path/to/lesion.jpg

    Optional:
        --model       path/to/best.pt   (YOLO weights)
        --conf        0.25              (confidence threshold)
        --no-clip                       (skip CLIP explanation)
        --clip-model  ViT-B-32          (CLIP backbone)
        --patient-id  "MR-2026-001"
        --age         45
        --gender      Male
        --save        output_report.txt
"""

import argparse
import os
import sys
from datetime import date

from PIL import Image as PILImage
from ultralytics import YOLO

from config import DATASETS, TRAIN_DEFAULTS, CLIP_DEFAULTS
from report_generator import PatientInfo, AIScreeningResult, generate_full_report
from clip_explainer import explain_finding, crop_detection, CLIP_AVAILABLE


# ── Locate the best trained YOLO model ──────────────────────────────
def find_best_model(domain: str) -> str:
    """Search runs/<domain>/ for the best.pt weights file."""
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


# ══════════════════════════════════════════════════════════════════════
#  YOLO PREDICTION  (detection & classification)
# ══════════════════════════════════════════════════════════════════════

def predict_detect(model: YOLO, image_path: str, conf: float, domain_cfg: dict):
    """
    Run YOLO detection.
    Returns (condition, confidence%, region_text, bbox_tuple_or_None).
    """
    results = model.predict(source=image_path, conf=conf, verbose=False)
    r = results[0]

    if r.boxes is None or len(r.boxes) == 0:
        return None, 0.0, "No abnormality detected", None

    # Pick the highest-confidence detection
    confs = r.boxes.conf.cpu().numpy()  # type: ignore[union-attr]
    classes = r.boxes.cls.cpu().numpy().astype(int)  # type: ignore[union-attr]
    best_idx = confs.argmax()

    class_id = classes[best_idx]
    class_name = model.names[class_id]
    confidence = float(confs[best_idx]) * 100.0
    condition = domain_cfg["condition_map"].get(class_name, class_name)

    box = r.boxes.xyxy[best_idx]
    region = (
        f"Detected region (bbox: x1={box[0]:.0f}, y1={box[1]:.0f}, "
        f"x2={box[2]:.0f}, y2={box[3]:.0f})"
    )

    return condition, confidence, region, tuple(box)


def predict_classify(model: YOLO, image_path: str, conf: float, domain_cfg: dict):
    """
    Run YOLO classification.
    Returns (condition, confidence%, region_text, None).
    """
    results = model.predict(source=image_path, conf=conf, verbose=False)
    r = results[0]

    probs = r.probs
    if probs is None:
        return None, 0.0, "Classification failed", None

    top1_idx = int(probs.top1)  # type: ignore[attr-defined]
    top1_conf = float(probs.top1conf) * 100.0  # type: ignore[attr-defined]
    class_name = model.names[top1_idx]

    condition = domain_cfg["condition_map"].get(class_name, class_name)
    region = "Entire lesion area (classification — no bounding box)"

    return condition, top1_conf, region, None


# ══════════════════════════════════════════════════════════════════════
#  CLIP EXPLANATION LAYER
# ══════════════════════════════════════════════════════════════════════

def run_clip_explanation(
    image_path: str,
    domain: str,
    yolo_class: str,
    yolo_confidence: float,
    bbox=None,
    clip_model: str = "ViT-B-32",
) -> dict:
    """
    Run CLIP explanation on the YOLO result.
    If detection → crop the bbox region first.
    If classification → use full image.
    """
    pil_image = PILImage.open(image_path).convert("RGB")

    # For detection tasks, crop the detected region for more focused analysis
    if bbox is not None:
        cropped = crop_detection(pil_image, bbox, padding=CLIP_DEFAULTS["crop_padding"])
        print(f"[CLIP] Analyzing cropped detection region ({cropped.size[0]}x{cropped.size[1]} px)")
    else:
        cropped = pil_image
        print(f"[CLIP] Analyzing full image ({cropped.size[0]}x{cropped.size[1]} px)")

    # Map clinical condition back to YOLO class name for CLIP prompt lookup
    cfg = DATASETS[domain]
    reverse_map = {v: k for k, v in cfg["condition_map"].items()}
    raw_class = reverse_map.get(yolo_class, yolo_class)

    explanation = explain_finding(
        image=cropped,
        domain=domain,
        yolo_class=raw_class,
        yolo_confidence=yolo_confidence,
        model_name=clip_model,
    )
    return explanation


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO + CLIP Medical Imaging Screening Pipeline"
    )
    p.add_argument("--domain", required=True, choices=["bone", "brain", "skin"])
    p.add_argument("--image",  required=True, help="Path to the input medical image")
    p.add_argument("--model",  default=None,  help="Path to YOLO weights (.pt)")
    p.add_argument("--conf",   type=float, default=0.25, help="YOLO confidence threshold")

    # CLIP options
    p.add_argument("--no-clip", action="store_true", help="Skip CLIP explanation")
    p.add_argument("--clip-model", default=CLIP_DEFAULTS["model_name"],
                   help=f"CLIP backbone (default: {CLIP_DEFAULTS['model_name']})")

    # Patient info
    p.add_argument("--patient-id", default="AUTO-GENERATED")
    p.add_argument("--age",        type=int, default=0)
    p.add_argument("--gender",     default="Not Specified")
    p.add_argument("--save",       default=None, help="Save report to this file path")
    return p.parse_args()


def main():
    args = parse_args()
    domain = args.domain
    cfg = DATASETS[domain]

    # ── 1. Locate YOLO model ────────────────────────────────────────
    model_path = args.model or find_best_model(domain)
    if not model_path or not os.path.isfile(model_path):
        sys.exit(
            f"[ERROR] No trained YOLO model found for domain '{domain}'.\n"
            f"        Train first:  python train.py --domain {domain}\n"
            f"        Or specify:   --model path/to/best.pt"
        )

    if not os.path.isfile(args.image):
        sys.exit(f"[ERROR] Image not found: {args.image}")

    print(f"[INFO] Domain      : {domain}")
    print(f"[INFO] YOLO Model  : {model_path}")
    print(f"[INFO] Image       : {args.image}")
    print(f"[INFO] CLIP Layer  : {'Disabled' if args.no_clip else args.clip_model}")

    # ── 2. YOLO prediction ──────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  STAGE 1: YOLO {'Detection' if cfg['task'] == 'detect' else 'Classification'}")
    print(f"{'─'*60}")

    model = YOLO(model_path)

    if cfg["task"] == "detect":
        condition, confidence, region, bbox = predict_detect(
            model, args.image, args.conf, cfg
        )
    else:
        condition, confidence, region, bbox = predict_classify(
            model, args.image, args.conf, cfg
        )

    if condition is None:
        print("\n[RESULT] No significant findings detected by YOLO.")
        return

    print(f"[YOLO] Prediction  : {condition}")
    print(f"[YOLO] Confidence  : {confidence:.1f}%")
    print(f"[YOLO] Region      : {region}")

    # ── 3. CLIP explanation ─────────────────────────────────────────
    clip_explanation = None
    if not args.no_clip:
        print(f"\n{'─'*60}")
        print(f"  STAGE 2: CLIP Explanation Layer")
        print(f"{'─'*60}")

        if not CLIP_AVAILABLE:
            print("[WARN] open-clip-torch not installed. Run: pip install open-clip-torch")
            print("[WARN] Skipping CLIP explanation.")
        else:
            clip_explanation = run_clip_explanation(
                image_path=args.image,
                domain=domain,
                yolo_class=condition,
                yolo_confidence=confidence,
                bbox=bbox,
                clip_model=args.clip_model,
            )
            print(f"[CLIP] Verification : {clip_explanation['clip_verification_score']*100:.1f}%")
            print(f"[CLIP] Abnormal     : {clip_explanation['clip_abnormal_score']*100:.1f}%")
            print(f"[CLIP] Top match    : {clip_explanation['clip_top_match']}")

            if clip_explanation["detail_scores"]:
                print(f"[CLIP] Top 3 class matches:")
                for cls, sc in clip_explanation["detail_scores"][:3]:
                    print(f"         {cls:30s}  {sc*100:.1f}%")

    # ── 4. Build report ─────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print(f"  STAGE 3: Report Generation")
    print(f"{'─'*60}")

    patient = PatientInfo(
        patient_id=args.patient_id,
        age=args.age,
        gender=args.gender,
        imaging_modality=cfg["imaging_modality"],
        body_part=cfg["body_part"],
        date_of_examination=str(date.today()),
    )

    ai_result = AIScreeningResult(
        predicted_condition=condition,
        confidence_score=confidence,
        affected_region=region,
        clip_explanation=(
            clip_explanation["explanation_text"] if clip_explanation else None
        ),
    )

    report = generate_full_report(patient, ai_result)
    print("\n" + report)

    # ── 5. Save ─────────────────────────────────────────────────────
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\n[INFO] Report saved to: {args.save}")


if __name__ == "__main__":
    main()
