"""
clip_explainer.py — CLIP-based explanation layer for medical imaging.
=====================================================================

Architecture:
  1. YOLO detects / classifies the abnormality  (WHERE + WHAT)
  2. CLIP explains the finding in natural language (WHY)

CLIP compares the detected region (or full image) against curated
medical text prompts and produces:
  - A verification score (does CLIP agree with YOLO?)
  - A ranked list of matching clinical descriptions
  - A natural-language explanation paragraph for the report

Uses OpenAI's CLIP (ViT-B/32) via the `open_clip` library (CPU mode).
"""

import os
from typing import List, Tuple, Optional

import torch
import numpy as np
from PIL import Image

try:
    import open_clip
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False


# ──────────────────────────────────────────────────────────────────────
#  Device selection (CPU only)
# ──────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return CPU device."""
    return torch.device("cpu")


# ──────────────────────────────────────────────────────────────────────
#  CLIP model loader (singleton-style)
# ──────────────────────────────────────────────────────────────────────

_clip_cache = {}

def load_clip(model_name: str = "ViT-B-32", pretrained: str = "openai"):
    """Load and cache the CLIP model + transforms."""
    if not CLIP_AVAILABLE:
        raise RuntimeError(
            "open_clip is not installed.  Run:  pip install open-clip-torch"
        )

    key = (model_name, pretrained)
    if key not in _clip_cache:
        device = get_device()
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device
        )
        tokenizer = open_clip.get_tokenizer(model_name)
        model.eval()
        _clip_cache[key] = (model, preprocess, tokenizer, device)
    return _clip_cache[key]


# ──────────────────────────────────────────────────────────────────────
#  Medical text prompts per domain
# ──────────────────────────────────────────────────────────────────────

MEDICAL_PROMPTS = {
    "bone": {
        "positive": [
            "An X-ray image showing a bone fracture",
            "A radiograph with a visible fracture line in the bone",
            "An X-ray demonstrating cortical disruption and fracture",
            "A skeletal X-ray with displaced bone fragments",
            "An X-ray showing a hairline fracture",
        ],
        "negative": [
            "A normal X-ray of a healthy bone with no fracture",
            "A radiograph showing normal bone structure",
            "An X-ray with no abnormalities",
        ],
        "detail_prompts": {
            "elbow positive":    "An X-ray showing an elbow fracture with cortical disruption",
            "fingers positive":  "A radiograph of a finger fracture with visible fracture line",
            "forearm fracture":  "An X-ray showing a forearm fracture involving radius or ulna",
            "humerus fracture":  "A radiograph demonstrating a humerus fracture",
            "humerus":           "An X-ray of the humerus with possible abnormality",
            "shoulder fracture": "A radiograph showing a shoulder fracture",
            "wrist positive":    "An X-ray demonstrating a wrist fracture involving distal radius",
        },
    },

    "brain": {
        "positive": [
            "An MRI scan showing a brain tumor",
            "A brain MRI with an intracranial mass lesion",
            "An MRI demonstrating a space-occupying lesion in the brain",
            "A brain MRI with abnormal enhancement suggesting neoplasm",
        ],
        "negative": [
            "A normal brain MRI with no tumor or mass",
            "An MRI of a healthy brain without abnormalities",
            "A brain MRI showing normal parenchyma",
        ],
        "detail_prompts": {
            "glioma":     "A brain MRI showing a glioma with irregular borders and heterogeneous enhancement",
            "meningioma": "A brain MRI demonstrating a meningioma with a well-defined dural-based mass",
            "pituitary":  "A brain MRI showing a pituitary tumor in the sellar region",
        },
    },

    "skin": {
        "positive": [
            "A dermoscopy image showing a malignant skin lesion",
            "A skin image with irregular pigmentation suggesting cancer",
            "A dermoscopic view of an atypical mole",
            "A skin lesion with asymmetry and irregular borders",
        ],
        "negative": [
            "A dermoscopy image of normal healthy skin",
            "A skin image showing a benign mole",
            "A dermoscopic view of normal skin texture",
        ],
        "detail_prompts": {
            "actinic keratosis":          "A dermoscopy image of actinic keratosis with rough scaly texture",
            "basal cell carcinoma":       "A dermoscopic image of basal cell carcinoma with pearly translucent appearance",
            "dermatofibroma":             "A dermoscopy image of dermatofibroma with central white scar-like area",
            "melanoma":                   "A dermoscopic image of melanoma with irregular borders and multiple colors",
            "nevus":                      "A dermoscopy image of a benign melanocytic nevus",
            "pigmented benign keratosis": "A dermoscopic image of pigmented benign keratosis",
            "seborrheic keratosis":       "A dermoscopy image of seborrheic keratosis with waxy stuck-on appearance",
            "squamous cell carcinoma":    "A dermoscopic image of squamous cell carcinoma with keratinization",
            "vascular lesion":            "A dermoscopy image of a vascular lesion with red-purple coloration",
        },
    },
}


# ──────────────────────────────────────────────────────────────────────
#  Core CLIP analysis functions
# ──────────────────────────────────────────────────────────────────────

def _encode_image(model, preprocess, image: Image.Image, device) -> torch.Tensor:
    """Preprocess and encode an image into CLIP embedding space."""
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(img_tensor)
        features = features / features.norm(dim=-1, keepdim=True)
    return features


def _encode_texts(model, tokenizer, texts: List[str], device) -> torch.Tensor:
    """Encode a list of text prompts into CLIP embedding space."""
    tokens = tokenizer(texts).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    return features


def clip_zero_shot_scores(
    image: Image.Image,
    text_prompts: List[str],
    model_name: str = "ViT-B-32",
) -> List[Tuple[str, float]]:
    """
    Compare an image against text prompts using CLIP.
    Returns list of (prompt, similarity_score) sorted descending.
    """
    model, preprocess, tokenizer, device = load_clip(model_name)

    img_feat = _encode_image(model, preprocess, image, device)
    txt_feat = _encode_texts(model, tokenizer, text_prompts, device)

    # Cosine similarity → softmax probabilities
    logits = (img_feat @ txt_feat.T).squeeze(0)
    probs = torch.softmax(logits * 100, dim=-1).cpu().numpy()

    results = list(zip(text_prompts, probs.tolist()))
    results.sort(key=lambda x: x[1], reverse=True)
    return results


# ──────────────────────────────────────────────────────────────────────
#  High-level explanation API
# ──────────────────────────────────────────────────────────────────────

def explain_finding(
    image: Image.Image,
    domain: str,
    yolo_class: str,
    yolo_confidence: float,
    model_name: str = "ViT-B-32",
) -> dict:
    """
    Generate a CLIP-based explanation for a YOLO detection.

    Returns dict with:
        clip_verification_score : float   (0-1, how much CLIP agrees)
        clip_top_match          : str     (best matching prompt)
        clip_abnormal_score     : float   (0-1, abnormal vs normal)
        detail_scores           : list    (class-specific prompt scores)
        explanation_text        : str     (paragraph for the report)
    """
    if not CLIP_AVAILABLE:
        return {
            "clip_verification_score": 0.0,
            "clip_top_match": "CLIP not available",
            "clip_abnormal_score": 0.0,
            "detail_scores": [],
            "explanation_text": "[CLIP explanation layer not available — install open-clip-torch]",
        }

    prompts_cfg = MEDICAL_PROMPTS.get(domain, {})
    if not prompts_cfg:
        return {
            "clip_verification_score": 0.0,
            "clip_top_match": f"No prompts for domain '{domain}'",
            "clip_abnormal_score": 0.0,
            "detail_scores": [],
            "explanation_text": f"[No CLIP prompts configured for domain '{domain}']",
        }

    # ── Step 1: Abnormal vs Normal classification ───────────────────
    abnormal_prompts = prompts_cfg["positive"]
    normal_prompts = prompts_cfg["negative"]
    all_prompts = abnormal_prompts + normal_prompts

    scores = clip_zero_shot_scores(image, all_prompts, model_name)
    score_map = dict(scores)

    abnormal_score = sum(score_map.get(p, 0) for p in abnormal_prompts)
    normal_score = sum(score_map.get(p, 0) for p in normal_prompts)

    # ── Step 2: Detail-level class matching ─────────────────────────
    detail_prompts = prompts_cfg.get("detail_prompts", {})
    detail_scores = []
    verification_score = 0.0

    if detail_prompts:
        detail_texts = list(detail_prompts.values())
        detail_keys = list(detail_prompts.keys())
        d_scores = clip_zero_shot_scores(image, detail_texts, model_name)
        d_map = dict(d_scores)

        for cls_name, prompt_text in detail_prompts.items():
            s = d_map.get(prompt_text, 0.0)
            detail_scores.append((cls_name, s))
            if cls_name == yolo_class:
                verification_score = s

        detail_scores.sort(key=lambda x: x[1], reverse=True)

    # ── Step 3: Generate explanation text ───────────────────────────
    top_match_prompt = scores[0][0] if scores else "N/A"
    top_detail = detail_scores[0] if detail_scores else (yolo_class, 0.0)

    # Determine agreement level
    if verification_score > 0.3:
        agreement = "strongly supports"
    elif verification_score > 0.15:
        agreement = "moderately supports"
    elif verification_score > 0.05:
        agreement = "weakly supports"
    else:
        agreement = "does not clearly support"

    explanation_text = (
        f"CLIP visual-language analysis {agreement} the YOLO detection of "
        f'"{yolo_class}" (CLIP verification: {verification_score*100:.1f}%, '
        f"YOLO confidence: {yolo_confidence:.1f}%). "
        f"The image most closely matches the description: \"{top_match_prompt}\" "
        f"(score: {scores[0][1]*100:.1f}%). "
        f"Abnormality likelihood: {abnormal_score*100:.1f}% abnormal vs "
        f"{normal_score*100:.1f}% normal. "
    )

    if detail_scores and top_detail[0] != yolo_class:
        explanation_text += (
            f"Note: CLIP's top class-level match is \"{top_detail[0]}\" "
            f"({top_detail[1]*100:.1f}%), which differs from YOLO's prediction. "
            f"Further clinical review is recommended."
        )
    elif detail_scores:
        explanation_text += (
            f"CLIP's class-level analysis is consistent with YOLO, "
            f"with \"{top_detail[0]}\" as the top match ({top_detail[1]*100:.1f}%)."
        )

    return {
        "clip_verification_score": verification_score,
        "clip_top_match": top_match_prompt,
        "clip_abnormal_score": abnormal_score,
        "detail_scores": detail_scores,
        "explanation_text": explanation_text,
    }


def crop_detection(
    image: Image.Image,
    bbox: Tuple[float, float, float, float],
    padding: int = 20,
) -> Image.Image:
    """Crop a detected region from the image with optional padding."""
    x1, y1, x2, y2 = bbox
    w, h = image.size
    x1 = max(0, int(x1) - padding)
    y1 = max(0, int(y1) - padding)
    x2 = min(w, int(x2) + padding)
    y2 = min(h, int(y2) + padding)
    return image.crop((x1, y1, x2, y2))
