"""Pure-code tests; no clinical datasets or internet access are required."""
from io import BytesIO
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scd_app.config import (
    BINARY_FIELDS, SCREENING_FIELDS, EXTENDED_FIELDS,
    SCREENING_FILE, EXTENDED_FILE, IMAGE_FILE, REFERENCE_DIR
)
from scd_app.clinical import parse_clinical_inputs, predict_clinical
from scd_app.image_analysis import (
    inspect_image, ImageInputError, prepare_image, image_descriptors, classify_image
)
from scd_app.reporting import evidence_availability, build_research_report


def valid_screening():
    values = {key: "No" for key in BINARY_FIELDS}
    values.update({"Age_Months": "72", "Hemoglobin_g_dL": "10.5"})
    return values


def test_auto_mode_selects_screening_without_hbs():
    check = parse_clinical_inputs(valid_screening(), "Auto")
    assert check["errors"] == []
    assert check["mode"] == "Screening"
    assert check["provided_count"] == 10
    assert check["values"]["Mother_SCT"] == 0


def test_auto_mode_selects_extended_when_hbs_available():
    values = valid_screening()
    values["Hb_Electrophoresis_HbS_Percentage"] = "45.2"
    check = parse_clinical_inputs(values, "Auto")
    assert check["errors"] == []
    assert check["mode"] == "Extended"
    assert check["provided_count"] == 11


def test_explicit_extended_requires_hbs():
    check = parse_clinical_inputs(valid_screening(), "Extended")
    assert check["errors"]
    assert any("HbS" in error for error in check["errors"])


def test_missing_boolean_is_not_treated_as_no():
    values = valid_screening()
    values["Father_SCT"] = None
    check = parse_clinical_inputs(values, "Screening")
    assert check["errors"]
    assert "Father_SCT" not in check["values"]


@pytest.mark.parametrize("invalid", ["101", "-0.1", "NaN", "text", "inf"])
def test_invalid_hbs_rejected(invalid):
    values = valid_screening()
    values["Hb_Electrophoresis_HbS_Percentage"] = invalid
    check = parse_clinical_inputs(values, "Extended")
    assert check["errors"]


def test_missing_hemoglobin_rejected():
    values = valid_screening()
    values["Hemoglobin_g_dL"] = ""
    assert parse_clinical_inputs(values)["errors"]


def test_out_of_source_age_generates_warning_not_diagnosis():
    values = valid_screening()
    values["Age_Months"] = "240"
    check = parse_clinical_inputs(values)
    assert not check["errors"] and check["notes"]


class DummyPredictor:
    classes_ = np.array([0, 1])
    def predict_proba(self, data):
        assert list(data.columns) == list(SCREENING_FIELDS)
        assert data.shape == (1, len(SCREENING_FIELDS))
        return np.array([[0.3, 0.7]])
    def predict(self, data):
        return np.array([1])


def test_inference_uses_exact_feature_order():
    data = parse_clinical_inputs(valid_screening())["values"]
    fake = DummyPredictor()
    fake.named_steps = {"classifier": fake}
    result = predict_clinical("Screening", data, model=fake)
    assert result["prediction"] == 1
    assert result["model_score"] == pytest.approx(0.7)


def make_image_bytes(fmt="PNG", size=(80, 100)):
    image = Image.new("RGB", size, color=(130, 78, 94))
    buf = BytesIO()
    image.save(buf,format=fmt)
    return buf.getvalue()


def test_image_format_and_aspect_preserving_padding():
    image, meta = inspect_image(make_image_bytes())
    assert meta["format"] == "PNG"
    arr = prepare_image(image)
    assert arr.shape == (224,224,3) and arr.dtype == np.float32
    assert arr.min() == 0  # black padding due to non-square input


def test_damaged_image_rejected():
    with pytest.raises(ImageInputError):
        inspect_image(b"not a microscope image")


def test_too_small_image_rejected():
    with pytest.raises(ImageInputError):
        inspect_image(make_image_bytes(size=(10,10)))


def test_oversized_image_rejected():
    with pytest.raises(ImageInputError):
        inspect_image(b"X" * (10 * 1024 * 1024 + 1))


class DummyImage:
    def predict(self, batch, verbose=0):
        assert batch.shape==(1,224,224,3)
        return np.array([[0.31]])


def test_image_uses_exported_validation_threshold():
    image, _=inspect_image(make_image_bytes())
    result=classify_image(image,model=DummyImage())
    assert result["prediction"]==1
    assert result["decision_threshold"]==pytest.approx(0.30)
    assert result["review_band_flag"] is True


def test_research_report_excludes_inputs_and_avoids_fusion():
    clinic = {"screening":{"model_name":"RF+SMOTENC","class_label":"positive",
              "model_score":0.55,"decision_threshold":0.5,"score_note":"raw"},
              "input_count":10,"hbs_provided":False}
    img = {"result":{"model_name":"EfficientNetB0","class_label":"negative",
              "model_score":0.1,"decision_threshold":0.3,"score_note":"raw",
              "review_band_flag":False}}
    report=build_research_report(clinic,img)
    assert "RF+SMOTENC" in report and "EfficientNetB0" in report
    assert "combined" in report and "unpaired" in report
    assert "72 months" not in report


def test_packaged_models_and_hashes_match():
    checksums=json.loads((REFERENCE_DIR/"model_checksums.json").read_text())
    for path in [SCREENING_FILE, EXTENDED_FILE, IMAGE_FILE]:
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path.name]


def test_image_artifact_saved_as_keras():
    import zipfile
    with zipfile.ZipFile(IMAGE_FILE) as archive:
        config=json.loads(archive.read("config.json"))
        assert config["class_name"]=="Functional"
        assert config["config"]["layers"][0]["config"]["batch_shape"] == [None,224,224,3]
