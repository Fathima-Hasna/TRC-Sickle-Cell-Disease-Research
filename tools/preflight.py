"""Basic local environment and model-inference checks.

Run after pip install -r requirements.txt. Uses only an illustrative test input
and a synthetic solid-color image. These are NOT clinical validation cases.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from PIL import Image
from scd_app.config import BINARY_FIELDS, IMAGE_THRESHOLD
from scd_app.clinical import parse_clinical_inputs, predict_clinical, assert_training_versions
from scd_app.image_analysis import classify_image

def main():
    print("Checking clinical model package versions...")
    assert_training_versions()
    demo={name:"No" for name in BINARY_FIELDS}
    demo.update({
        "Age_Months":"72",
        "Hemoglobin_g_dL":"10.5",
        "Hb_Electrophoresis_HbS_Percentage":"35.0",
    })
    parsed=parse_clinical_inputs(demo,mode="Extended")
    assert not parsed["errors"], parsed["errors"]
    for mode in ["Screening","Extended"]:
        result=predict_clinical(mode,parsed["values"])
        print(mode,"model loaded; score:",round(result["model_score"],5))
    print("Checking EfficientNetB0 model on synthetic image...")
    blank=Image.new("RGB",(120,90),color=(115,90,110))
    result=classify_image(blank)
    assert result["decision_threshold"]==IMAGE_THRESHOLD
    print("Image model loaded; synthetic-image score:",round(result["model_score"],5))
    print("Preflight checks passed. This is not notebook prediction parity.")

if __name__=="__main__":
    main()
