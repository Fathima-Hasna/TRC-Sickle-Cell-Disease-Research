"""Input validation and inference using the original saved clinical pipelines."""
import math
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import (
    SCREENING_FILE, EXTENDED_FILE, SCREENING_FIELDS, EXTENDED_FIELDS,
    BINARY_FIELDS, NUMERIC_LIMITS, SOURCE_RANGES, FIELD_LABELS,
    CLINICAL_METADATA,
)

class ModelLoadError(RuntimeError):
    pass

def parse_clinical_inputs(raw_values, mode="Auto"):
    """Return validated values, issues and the appropriate clinical pathway.

    Missing values are never silently interpreted as No or zero.
    """
    if mode not in ("Auto", "Screening", "Extended"):
        raise ValueError("Invalid analysis mode.")

    result = {}
    errors, notes = [], []
    required_core = set(SCREENING_FIELDS)
    required = required_core | (
        {"Hb_Electrophoresis_HbS_Percentage"} if mode == "Extended" else set()
    )

    for key in EXTENDED_FIELDS:
        value = raw_values.get(key)
        missing = value is None or (isinstance(value, str) and not value.strip())
        if missing:
            if key in required:
                errors.append(f"{FIELD_LABELS[key]} is required.")
            continue

        if key in BINARY_FIELDS:
            if isinstance(value, str):
                normalized = value.strip().lower()
                if normalized in ("yes", "1"):
                    parsed = 1
                elif normalized in ("no", "0"):
                    parsed = 0
                else:
                    errors.append(f"Choose Yes or No for {FIELD_LABELS[key]}.")
                    continue
            elif value in (0, 1) and not isinstance(value, bool):
                parsed = int(value)
            else:
                errors.append(f"Choose Yes or No for {FIELD_LABELS[key]}.")
                continue
        else:
            try:
                parsed = float(value)
                if not math.isfinite(parsed):
                    raise ValueError()
            except (TypeError, ValueError, OverflowError):
                errors.append(f"{FIELD_LABELS[key]} must contain a valid number.")
                continue
            lower, upper = NUMERIC_LIMITS[key]
            if not (lower <= parsed <= upper):
                errors.append(f"{FIELD_LABELS[key]} must be between {lower} and {upper}.")
                continue
            if key == "Age_Months" and not parsed.is_integer():
                errors.append("Age in months must be a whole number.")
                continue
            if key == "Age_Months":
                parsed = int(parsed)
            observed_min, observed_max = SOURCE_RANGES[key]
            if not observed_min <= parsed <= observed_max:
                notes.append(
                    f"{FIELD_LABELS[key]} falls outside the range observed in the "
                    "source dataset. This is not a clinical reference interval."
                )
        result[key] = parsed

    has_core = all(key in result for key in SCREENING_FIELDS)
    has_hbs = "Hb_Electrophoresis_HbS_Percentage" in result

    if not has_core:
        for key in SCREENING_FIELDS:
            if key not in result and not any(FIELD_LABELS[key] in e for e in errors):
                errors.append(f"{FIELD_LABELS[key]} is required.")
    if mode == "Auto":
        selected = "Extended" if has_hbs else "Screening"
    else:
        selected = mode

    if selected == "Extended" and not has_hbs:
        if not any("HbS percentage" in e for e in errors):
            errors.append("HbS percentage (%) is required for Extended analysis.")

    return {
        "values": result,
        "errors": list(dict.fromkeys(errors)),
        "notes": list(dict.fromkeys(notes)),
        "mode": selected,
        "has_core": has_core,
        "has_hbs": has_hbs,
        "provided_count": len(result),
    }

def assert_training_versions():
    """Prevent loading incompatible pickle-based model artifacts."""
    import sklearn
    import imblearn
    expected = CLINICAL_METADATA["versions"]
    diffs = []
    for actual, label, key in [
        (sklearn.__version__, "scikit-learn", "sklearn"),
        (imblearn.__version__, "imbalanced-learn", "imblearn"),
    ]:
        if actual != expected[key]:
            diffs.append(f"{label}: installed {actual}; trained with {expected[key]}")
    if diffs:
        raise ModelLoadError(
            "Incompatible clinical model dependencies. Use the pinned requirements "
            "and a clean Python environment. " + "; ".join(diffs)
        )

@lru_cache(maxsize=2)
def load_clinical_model(mode):
    """Only trusted, locally supplied research artifacts are ever loaded."""
    assert_training_versions()
    import joblib
    if mode == "Screening":
        path, expected = SCREENING_FILE, SCREENING_FIELDS
    elif mode == "Extended":
        path, expected = EXTENDED_FILE, EXTENDED_FIELDS
    else:
        raise ValueError("Unknown clinical model mode.")
    if not path.is_file():
        raise ModelLoadError(f"Required model artifact missing: {path.name}")
    try:
        model = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Unable to load {mode} model: {exc}") from exc
    if not callable(getattr(model, "predict_proba", None)):
        raise ModelLoadError(f"{mode} artifact has no prediction-probability method.")
    actual = list(getattr(model, "feature_names_in_", expected))
    if actual != list(expected):
        raise ModelLoadError(
            f"{mode} model input schema differs from verified metadata: {actual}"
        )
    return model

def predict_clinical(mode, validated_values, model=None):
    """Return an independent SCD-status classification and raw model score."""
    expected = SCREENING_FIELDS if mode == "Screening" else EXTENDED_FIELDS
    missing = [name for name in expected if name not in validated_values]
    if missing:
        raise ValueError("Missing required clinical inputs: " + ", ".join(missing))
    ordered = pd.DataFrame(
        [{key: validated_values[key] for key in expected}], columns=expected
    )
    pipeline = model if model is not None else load_clinical_model(mode)
    classes = list(getattr(pipeline, "classes_",
                           pipeline.named_steps["classifier"].classes_))
    if classes != [0, 1]:
        raise ModelLoadError(f"Unexpected model classes: {classes}")
    score = float(pipeline.predict_proba(ordered)[0, classes.index(1)])
    if not math.isfinite(score) or not (0 <= score <= 1):
        raise ModelLoadError("Model returned an invalid classification score.")
    pred = int(pipeline.predict(ordered)[0])
    if pred not in (0, 1):
        raise ModelLoadError("Model returned an unexpected target class.")
    return {
        "pathway": mode,
        "model_name": "Random Forest + SMOTENC",
        "prediction": pred,
        "class_label": "SCD-positive dataset label" if pred else "SCD-negative dataset label",
        "model_score": score,
        "decision_threshold": 0.5,  # sklearn RF predict default rule for binary classes
        "feature_count": len(expected),
        "score_note": "Uncalibrated model output, not a confirmed disease probability.",
    }

def global_feature_importance(mode, top_n=7):
    """Global trained RF importances with the correct transformed feature names."""
    pipeline = load_clinical_model(mode)
    prep = pipeline.named_steps["preprocessor"]
    names = [
        name.split("__", 1)[-1] for name in prep.get_feature_names_out()
    ]
    importance = pipeline.named_steps["classifier"].feature_importances_
    if len(names) != len(importance):
        raise ModelLoadError("Preprocessed feature names do not match importance scores.")
    data = pd.DataFrame({"Feature": names, "Importance": importance})
    return data.sort_values("Importance", ascending=False).head(top_n)
