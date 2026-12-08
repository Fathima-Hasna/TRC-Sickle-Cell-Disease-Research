"""Settings verified against the supplied exported model metadata."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
REFERENCE_DIR = ROOT / "reference"

SCREENING_FILE = MODEL_DIR / "clinical_screening_smotenc.joblib"
EXTENDED_FILE = MODEL_DIR / "clinical_extended_smotenc.joblib"
IMAGE_FILE = MODEL_DIR / "image_efficientnetb0.keras"

def load_json(filename):
    return json.loads((REFERENCE_DIR / filename).read_text(encoding="utf-8"))

CLINICAL_METADATA = load_json("clinical_model_metadata.json")
IMAGE_METADATA_ALL = load_json("image_model_metadata.json")
IMAGE_DECISION = load_json("image_model_decision.json")

SCREENING_FIELDS = tuple(CLINICAL_METADATA["screening_features"])
EXTENDED_FIELDS = tuple(CLINICAL_METADATA["extended_features"])
IMAGE_SELECTED = IMAGE_DECISION["selected_model_by_validation"]
if IMAGE_SELECTED != "EfficientNetB0":
    raise RuntimeError("Selected image architecture differs from packaged model.")
IMAGE_CONFIG = IMAGE_METADATA_ALL[IMAGE_SELECTED]
IMAGE_THRESHOLD = float(IMAGE_DECISION["classification_threshold"])
REFERRAL_MARGIN = float(IMAGE_CONFIG["referral_margin"])

# Validation bounds are broad entry sanity limits, not medical reference intervals.
NUMERIC_LIMITS = {
    "Age_Months": (0, 1200),
    "Hemoglobin_g_dL": (0.01, 30),
    "Hb_Electrophoresis_HbS_Percentage": (0, 100),
}
# Ranges observed in the uploaded source dataset (not clinical normal ranges).
SOURCE_RANGES = {
    "Age_Months": (6, 179),
    "Hemoglobin_g_dL": (5.886960706, 14.34894969),
    "Hb_Electrophoresis_HbS_Percentage": (1.575079314, 100.0),
}
FIELD_LABELS = {
    "Age_Months": "Age (months)",
    "Father_SCT": "Father's sickle-cell trait status",
    "Mother_SCT": "Mother's sickle-cell trait status",
    "Family_History_SCD": "Family history of SCD",
    "Fatigue": "Fatigue",
    "Jaundice": "Jaundice",
    "Swelling_Hands_Feet": "Swelling of hands or feet",
    "Frequent_Infections": "Frequent infections",
    "Pain_Crises_Ever": "Previous pain crises",
    "Hemoglobin_g_dL": "Hemoglobin (g/dL)",
    "Hb_Electrophoresis_HbS_Percentage": "HbS percentage (%)",
}
BINARY_FIELDS = tuple(x for x in SCREENING_FIELDS if x not in ("Age_Months","Hemoglobin_g_dL"))
RESEARCH_NOTICE = (
    "Research use only. These models classify labels in secondary datasets; "
    "they are not validated for clinical diagnosis, treatment decisions, or "
    "prediction of future SCD complications."
)
