"""Compare sampled original test images with the Kaggle EfficientNetB0 scores.

Requires the original image dataset with Positive/Unlabelled and Negative/Clear.
Run using the pinned TensorFlow/Keras environment. A parity test cannot be completed
using model files alone because a reference image is required.

Usage:
 python tools/check_image_reproduction.py --images /path/to/extracted/image/dataset --count 5
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
from scd_app.config import REFERENCE_DIR
from scd_app.image_analysis import load_image_model, classify_image

def find_source(image_root, recorded_path):
    normalized=str(recorded_path).replace("\\","/")
    for segment in (
        "Positive/Unlabelled/", "Positive/Unlabeled/", "Negative/Clear/"
    ):
        if segment in normalized:
            suffix=normalized.split(segment,1)[1]
            pattern=segment+suffix
            exact=image_root/pattern
            if exact.exists():
                return exact
            matches=[
                p for p in image_root.rglob(Path(suffix).name)
                if p.as_posix().endswith(pattern)
            ]
            if len(matches)==1:
                return matches[0]
    raise FileNotFoundError("No unique matching original image: "+normalized)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",type=Path,required=True)
    parser.add_argument("--count",type=int,default=5)
    args=parser.parse_args()
    table=pd.read_csv(REFERENCE_DIR/"image_test_prediction_scores.csv")
    if args.count<1:
        raise ValueError("--count must be >=1")
    sample=table.sample(n=min(args.count,len(table)),random_state=42)
    model=load_image_model()
    failures=[]
    for _,row in sample.iterrows():
        path=find_source(args.images,row["path"])
        with Image.open(path) as img:
            result=classify_image(img,model=model)
        expected_score=float(row["EfficientNetB0_score"])
        delta=abs(result["model_score"]-expected_score)
        ok=delta<=1e-3 and result["prediction"]==int(row["EfficientNetB0_prediction"])
        print(path.name, "difference",round(delta,7),"PASS" if ok else "FAIL")
        if not ok: failures.append(str(path))
    if failures:
        raise AssertionError("Prediction mismatch for: "+", ".join(failures))
    print("Prediction parity passed for",len(sample),"sample images.")

if __name__=="__main__":
    main()
