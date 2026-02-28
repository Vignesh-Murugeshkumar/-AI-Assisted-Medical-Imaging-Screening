"""
Demo: Generate a sample AI-assisted medical imaging screening report.
Run this script to produce both English and Tamil reports to the console
and optionally save them to a text file.

This demo shows the report format with sample YOLO + CLIP output.
"""

from report_generator import PatientInfo, AIScreeningResult, generate_full_report

# ──────────────────────────────────────────────
#  Sample patient & AI screening data
# ──────────────────────────────────────────────

patient = PatientInfo(
    patient_id="MR-2026-004571",
    age=54,
    gender="Male",
    imaging_modality="X-ray",
    body_part="Chest",
    date_of_examination="2026-02-28",
)

# Simulated YOLO detection + CLIP explanation output
ai_result = AIScreeningResult(
    predicted_condition="Pulmonary Nodule",
    confidence_score=87.3,
    affected_region="Right Lower Lobe",
    clip_explanation=(
        'CLIP visual-language analysis strongly supports the YOLO detection of '
        '"Pulmonary Nodule" (CLIP verification: 34.2%, YOLO confidence: 87.3%). '
        'The image most closely matches the description: "An X-ray image showing '
        'a pulmonary nodule in the lower lobe" (score: 38.5%). '
        'Abnormality likelihood: 72.1% abnormal vs 27.9% normal. '
        'CLIP\'s class-level analysis is consistent with YOLO, '
        'with "Pulmonary Nodule" as the top match (34.2%).'
    ),
)

# ──────────────────────────────────────────────
#  Generate & display
# ──────────────────────────────────────────────

report = generate_full_report(patient, ai_result)
print(report)

# Save to file
output_path = "sample_report_output.txt"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(report)

print(f"\n[INFO] Report saved to: {output_path}")
