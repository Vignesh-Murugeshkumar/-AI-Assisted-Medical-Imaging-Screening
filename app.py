"""
app.py — Flask web frontend for the Medical Imaging Screening Pipeline.
========================================================================

Provides:
  - Image upload (drag-and-drop or file picker)
  - Domain selection (bone / brain / skin)
  - Patient info form
  - YOLO + CLIP analysis
  - Report display (English + Tamil)
  - Download report as .txt

Usage:
    python app.py
    → opens http://127.0.0.1:5000
"""

import os
import uuid
import traceback
from datetime import date, datetime

from flask import (
    Flask, render_template, request, jsonify,
    send_file, session
)
from werkzeug.utils import secure_filename

from config import DATASETS, CLIP_DEFAULTS
from report_generator import PatientInfo, AIScreeningResult, generate_full_report
from predict import (
    find_best_model, predict_detect, predict_classify,
    run_clip_explanation, CLIP_AVAILABLE,
)
from ultralytics import YOLO

# ── App setup ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"}

# ── YOLO model cache (load once, reuse across requests) ──────────────
_yolo_cache: dict[str, YOLO] = {}

def _get_yolo_model(domain: str) -> YOLO | None:
    """Return a cached YOLO model for the domain, or None."""
    if domain not in _yolo_cache:
        model_path = find_best_model(domain)
        if not model_path or not os.path.isfile(model_path):
            return None
        print(f"[CACHE] Loading YOLO model for '{domain}' from {model_path}")
        _yolo_cache[domain] = YOLO(model_path)
    return _yolo_cache[domain]


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.secret_key = "medreport-secret-key-change-in-production"
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ── Routes ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Render the main upload page."""
    domains = {k: v["body_part"] for k, v in DATASETS.items()}
    return render_template("index.html", domains=domains, clip_available=CLIP_AVAILABLE)


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Accept image + form data → run YOLO + CLIP → return JSON with report.
    """
    try:
        # ── Validate inputs ─────────────────────────────────────────
        if "image" not in request.files:
            return jsonify({"error": "No image file uploaded."}), 400

        file = request.files["image"]
        if not file.filename or file.filename == "" or not _allowed_file(file.filename):
            return jsonify({"error": "Invalid file. Use PNG, JPG, BMP, TIFF, or WEBP."}), 400

        domain = request.form.get("domain", "").strip()
        if domain not in DATASETS:
            return jsonify({"error": f"Invalid domain: '{domain}'."}), 400

        # ── Save uploaded file ──────────────────────────────────────
        ext = secure_filename(file.filename).rsplit(".", 1)[1].lower()
        unique_name = f"{uuid.uuid4().hex}.{ext}"
        image_path = os.path.join(UPLOAD_DIR, unique_name)
        file.save(image_path)

        # ── Patient info ────────────────────────────────────────────
        patient_id = request.form.get("patient_id", "").strip() or f"WEB-{uuid.uuid4().hex[:8].upper()}"
        age = int(request.form.get("age", 0) or 0)
        gender = request.form.get("gender", "Not Specified").strip() or "Not Specified"
        use_clip = request.form.get("use_clip", "true").lower() == "true"
        conf_threshold = float(request.form.get("conf", "0.25") or 0.25)

        cfg = DATASETS[domain]

        # ── 1. Load YOLO model (cached) ─────────────────────────────
        import time as _time
        t0 = _time.perf_counter()

        model = _get_yolo_model(domain)
        if model is None:
            return jsonify({
                "error": (
                    f"No trained YOLO model found for '{domain}'. "
                    f"Train first: python train.py --domain {domain}"
                )
            }), 400

        print(f"[TIMER] Model load: {_time.perf_counter()-t0:.2f}s")

        # ── 2. YOLO prediction ──────────────────────────────────────
        t1 = _time.perf_counter()
        if cfg["task"] == "detect":
            condition, confidence, region, bbox = predict_detect(
                model, image_path, conf_threshold, cfg
            )
        else:
            condition, confidence, region, bbox = predict_classify(
                model, image_path, conf_threshold, cfg
            )
        print(f"[TIMER] YOLO predict: {_time.perf_counter()-t1:.2f}s")

        if condition is None:
            # No findings — still generate a report
            condition = "No significant abnormality detected"
            confidence = 0.0
            region = "N/A"

        # ── 3. CLIP explanation ─────────────────────────────────────
        clip_text = None
        clip_data = None
        if use_clip and CLIP_AVAILABLE and confidence > 0:
            t2 = _time.perf_counter()
            clip_data = run_clip_explanation(
                image_path=image_path,
                domain=domain,
                yolo_class=condition,
                yolo_confidence=confidence,
                bbox=bbox,
                clip_model=CLIP_DEFAULTS["model_name"],
            )
            clip_text = clip_data["explanation_text"]
            print(f"[TIMER] CLIP explain: {_time.perf_counter()-t2:.2f}s")

        # ── 4. Build report ─────────────────────────────────────────
        patient = PatientInfo(
            patient_id=patient_id,
            age=age,
            gender=gender,
            imaging_modality=cfg["imaging_modality"],
            body_part=cfg["body_part"],
            date_of_examination=str(date.today()),
        )

        ai_result = AIScreeningResult(
            predicted_condition=condition,
            confidence_score=confidence,
            affected_region=region,
            clip_explanation=clip_text,
        )

        report = generate_full_report(patient, ai_result)

        # ── 5. Save report to file for download ────────────────────
        report_filename = f"report_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        report_filename = secure_filename(report_filename)
        report_path = os.path.join(REPORT_DIR, report_filename)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)

        # ── 6. Build response ──────────────────────────────────────
        response = {
            "success": True,
            "report": report,
            "report_filename": report_filename,
            "summary": {
                "domain": domain,
                "condition": condition,
                "confidence": round(confidence, 1),
                "region": region,
                "modality": cfg["imaging_modality"],
                "body_part": cfg["body_part"],
                "clip_used": clip_text is not None,
            },
        }

        if clip_data:
            response["clip"] = {
                "verification": round(clip_data["clip_verification_score"] * 100, 1),
                "abnormal_score": round(clip_data["clip_abnormal_score"] * 100, 1),
                "top_match": clip_data["clip_top_match"],
            }

        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500


@app.route("/download/<filename>")
def download_report(filename):
    """Download a generated report as a .txt file."""
    safe_name = secure_filename(filename)
    filepath = os.path.join(REPORT_DIR, safe_name)
    if not os.path.isfile(filepath):
        return jsonify({"error": "Report not found."}), 404
    return send_file(
        filepath,
        as_attachment=True,
        download_name=safe_name,
        mimetype="text/plain; charset=utf-8",
    )


# ── Startup: pre-warm models in background ─────────────────────────────
def _prewarm():
    """Pre-load YOLO + CLIP models in a background thread."""
    import threading, time as _t
    def _worker():
        _t.sleep(1)  # let Flask finish startup
        # Pre-load available YOLO models
        for dom in DATASETS:
            m = _get_yolo_model(dom)
            if m:
                print(f"[PREWARM] YOLO '{dom}' ready")
        # Pre-load CLIP model
        if CLIP_AVAILABLE:
            try:
                from clip_explainer import load_clip
                t0 = _t.perf_counter()
                load_clip()
                print(f"[PREWARM] CLIP model ready ({_t.perf_counter()-t0:.1f}s)")
            except Exception as e:
                print(f"[PREWARM] CLIP load failed: {e}")
    threading.Thread(target=_worker, daemon=True).start()


# ── Run ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  Medical Imaging Screening — Web Interface")
    print("  http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    _prewarm()
    app.run(debug=True, use_reloader=False, host="127.0.0.1", port=5000)
