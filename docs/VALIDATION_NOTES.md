# Model verification and testing status

Verification date: 8 December 2026.

## Supplied artifact inventory

**Clinical archive:** `SCD_Sensitivity_Results_Kaggle.zip`

- ZIP integrity check: passed.
- Six saved research-only Random Forest pipelines present.
- The application packages only the two SMOTENC candidates:
  - `clinical_screening_smotenc.joblib` (10 structured inputs).
  - `clinical_extended_smotenc.joblib` (11 inputs, including HbS%).
- Recorded training environment: Python 3.13.15, scikit-learn **1.6.1**, imbalanced-learn **0.14.2**.
- Training-only repeated CV F1 means: Screening SMOTENC **0.648662**; Extended SMOTENC **0.830599**.
- Original previously used holdout F1 values for these newer SMOTENC alternatives: Screening **0.619718**; Extended **0.852941**. These are exploratory comparisons using an already-used test set.

**Image archive:** `SCD_Image_Research_Results.zip`

- ZIP integrity check: passed.
- The selected `EfficientNetB0_best.keras` file is included and copied as `image_efficientnetb0.keras`.
- The archived validation selection file states: **EfficientNetB0**, threshold **0.30**, referral margin **0.06969372928142548**.
- Saved model architecture inspected: Keras 3.13.2, 224 × 224 × 3 input, one sigmoid-style output; normalization is inside the saved EfficientNetB0.
- Validation F1 for EfficientNetB0: **0.953846**.
- Exploratory previously used test F1 for EfficientNetB0: **0.930233**; MobileNetV2's previously used test F1 was **0.944882**. The prototype preserves the validation-selected model, rather than selecting again using the test data.
- The review-band margin was obtained from a simulated validation referral procedure. It is not a calibrated uncertainty interval or proof of clinical reliability.
- No patient-independent or independent Omani clinical validation demonstrated.

## Checks completed in this working environment

1. Both result archives passed ZIP integrity tests.
2. All referenced model artifacts and metadata were found and their SHA-256 hashes recorded.
3. The EfficientNetB0 Keras artifact loaded with Keras 3.13.2 using the available PyTorch backend.
4. A single **synthetic solid-color test image** produced a finite EfficientNetB0 classification score. This confirms basic artifact loading/inference only; it is **not** a notebook-vs-app prediction parity test or diagnostic performance result.
5. Source code passed syntax checks.
6. The supplied pure-code unit tests cover missing inputs, binary Yes/No handling, HbS percentage limits, image validation, exact feature ordering using a mock predictor, model metadata, and reporting.
7. The model metadata and validation-derived threshold were used without modification.

## Checks not yet completed

- **Clinical model loading in the deployment environment:** The current execution environment has scikit-learn 1.8.0. The research models were saved under scikit-learn 1.6.1; loading failed due to an internal class removed in 1.8.0. The application refuses to load incompatible model versions and specifies the original versions in `requirements.txt`. This must be retested after installing the pinned versions.
- **Original-data prediction parity:** Requires the source clinical CSV and original microscope images under a working environment with compatible packages. Two optional scripts are included in `tools/`. The result archives alone do not contain the full microscope dataset needed for the image parity check.
- **Full Streamlit interface run:** The current execution environment did not have Streamlit or TensorFlow installed. The actual UI and TensorFlow-backend inference must be tested in the deployment environment.
- **Usability assessment:** To be performed with demonstration data. No participants or observations are invented.

## Responsible interpretation

Model files are trusted user-supplied research outputs. Loading an arbitrary `.joblib` file from an unknown external party can execute code; this application does not accept model uploads.

The clinical and microscopic models use separate training datasets. Their outputs may be displayed in the same dashboard but must not be combined into one probability or presented as mutually confirming evidence.

The clinical HbS% field is associated with electrophoresis and may overlap with label determination. It cannot be used to claim an entirely pre-confirmatory screening model.

A future-risk model for VOC or organ damage was not supplied. The application intentionally contains no future-complication prediction.

## Model selection rationale

The archived clinical sensitivity report conditionally identifies SMOTENC as the preferred mixed-data candidate because it preserves binary predictors in synthetic examples and has slightly higher training-CV recall/F1 than ordinary SMOTE. These differences are small and do not prove clinical superiority.

The image archive records EfficientNetB0 as the validation-selected candidate. Its threshold and review band were determined from validation data, not chosen from exploratory test results.

## Release conditions

Before presenting the prototype as functional, the project should:

- run the app in a clean pinned environment;
- verify clinical and image inference against known reference inputs from the notebooks;
- confirm malformed inputs are rejected;
- document test results and record the app software versions;
- conduct a basic usability check using non-identifiable demonstration data.
