"""
Dataset & model configuration for the three medical imaging domains.
Maps each domain to its dataset path, YOLO task type, class names, and
the clinical metadata needed by the report generator.
"""

import os

# ── Base paths (relative to project root) ─────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ══════════════════════════════════════════════════════════════════════
#  DATASET REGISTRY
# ══════════════════════════════════════════════════════════════════════

DATASETS = {
    # ── 1. Bone Fracture Detection (YOLO detect) ─────────────────────
    "bone": {
        "task": "detect",
        "data_yaml": os.path.join(BASE_DIR, "bone", "BoneFractureYolo8", "data.yaml"),
        "classes": [
            "elbow positive",
            "fingers positive",
            "forearm fracture",
            "humerus fracture",
            "humerus",
            "shoulder fracture",
            "wrist positive",
        ],
        # Report-generator metadata
        "imaging_modality": "X-ray",
        "body_part": "Bone / Musculoskeletal",
        "condition_map": {
            # YOLO class name  →  formal clinical condition name
            "elbow positive":    "Elbow Fracture",
            "fingers positive":  "Finger Fracture",
            "forearm fracture":  "Forearm Fracture",
            "humerus fracture":  "Humerus Fracture",
            "humerus":           "Humerus Abnormality",
            "shoulder fracture": "Shoulder Fracture",
            "wrist positive":    "Wrist Fracture",
        },
    },

    # ── 2. Brain Tumor Detection (YOLO detect) ───────────────────────
    "brain": {
        "task": "detect",
        "data_yaml": os.path.join(BASE_DIR, "braintumor", "BrainTumor", "BrainTumorYolov8", "data.yaml"),
        "classes": [
            "glioma",
            "meningioma",
            "pituitary",
        ],
        "imaging_modality": "MRI",
        "body_part": "Brain",
        "condition_map": {
            "glioma":     "Glioma (Brain Tumor)",
            "meningioma": "Meningioma (Brain Tumor)",
            "pituitary":  "Pituitary Tumor",
        },
    },

    # ── 3. Skin Cancer Classification (YOLO classify) ────────────────
    "skin": {
        "task": "classify",
        "data_dir": os.path.join(
            BASE_DIR, "skin",
            "Skin cancer ISIC The International Skin Imaging Collaboration",
        ),
        "classes": [
            "actinic keratosis",
            "basal cell carcinoma",
            "dermatofibroma",
            "melanoma",
            "nevus",
            "pigmented benign keratosis",
            "seborrheic keratosis",
            "squamous cell carcinoma",
            "vascular lesion",
        ],
        "imaging_modality": "Dermoscopy",
        "body_part": "Skin",
        "condition_map": {
            "actinic keratosis":          "Actinic Keratosis",
            "basal cell carcinoma":       "Basal Cell Carcinoma",
            "dermatofibroma":             "Dermatofibroma",
            "melanoma":                   "Melanoma",
            "nevus":                      "Melanocytic Nevus (Benign Mole)",
            "pigmented benign keratosis": "Pigmented Benign Keratosis",
            "seborrheic keratosis":       "Seborrheic Keratosis",
            "squamous cell carcinoma":    "Squamous Cell Carcinoma",
            "vascular lesion":            "Vascular Lesion",
        },
    },
}


# ── Training hyper-parameter defaults ─────────────────────────────────
TRAIN_DEFAULTS = {
    "epochs": 50,
    "imgsz": 640,
    "batch": 16,
    "patience": 10,      # early-stopping patience
    "device": "cpu",      # CPU only
    "project": os.path.join(BASE_DIR, "runs"),
}


# ── CLIP explanation layer config ─────────────────────────────────────
CLIP_DEFAULTS = {
    "model_name": "ViT-B-32",      # CLIP backbone
    "pretrained": "openai",         # pretrained weights source
    "crop_padding": 20,             # pixels of padding around YOLO bbox
}
