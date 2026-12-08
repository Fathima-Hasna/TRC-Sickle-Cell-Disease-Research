"""Compare the exported SMOTENC models with the recorded Kaggle test metrics.

Usage:
  python tools/check_clinical_reproduction.py --csv /path/to/sickle_cell_patients_report.csv

Run with scikit-learn 1.6.1 and imbalanced-learn 0.14.2.
The source CSV is never edited or copied into this project.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from scd_app.config import REFERENCE_DIR, SCREENING_FIELDS, EXTENDED_FIELDS
from scd_app.clinical import load_clinical_model

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",type=Path,required=True)
    args=parser.parse_args()
    df=pd.read_csv(args.csv)
    if len(df)!=1125:
        raise RuntimeError("The CSV is not the original 1,125-row file.")
    _,test=train_test_split(
        np.arange(len(df)),test_size=.2,random_state=42,
        stratify=df["Sickle_Cell_Status"]
    )
    expected=pd.read_csv(REFERENCE_DIR/"clinical_training_only_cv.csv")
    holdout_file=REFERENCE_DIR/"clinical_holdout_smote_smotenc_weighted.csv"
    recorded=pd.read_csv(holdout_file)
    y_true=df.iloc[test]["Sickle_Cell_Status"]
    for mode,cols in [("Screening",SCREENING_FIELDS),("Extended",EXTENDED_FIELDS)]:
        model=load_clinical_model(mode)
        X=df.iloc[test][list(cols)]
        pred=model.predict(X)
        observed={
          "Accuracy":accuracy_score(y_true,pred),
          "Precision":precision_score(y_true,pred),
          "Recall":recall_score(y_true,pred),
          "F1":f1_score(y_true,pred)
        }
        original=recorded.loc[
            (recorded.Feature_Set==mode)&(recorded.Method=="SMOTENC")
        ].iloc[0]
        for key,value in observed.items():
            if not np.isclose(value,float(original[key]),atol=1e-9):
                raise AssertionError(
                    f"{mode} {key}: model={value}, Kaggle report={original[key]}"
                )
        print(f"{mode}: PASS",observed)
    print("All clinical prediction results match the saved holdout metrics.")

if __name__=="__main__":
    main()
