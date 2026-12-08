<div align="center">

# Sickle Cell Disease | AI Research Prototype

### Availability-Aware Clinical and Blood-Smear Image Analysis

**An interactive Streamlit research prototype developed as part of the TRC undergraduate project at Middle East College, Oman.**

[!\[Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python\&logoColor=white)](https://www.python.org/)
[!\[Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit\&logoColor=white)](https://streamlit.io/)
!\[Status](https://img.shields.io/badge/Status-Research%20Prototype-64748B)
!\[Use](https://img.shields.io/badge/Use-Not%20for%20Clinical%20Diagnosis-B45309)

**Research use only. This application is not a medical diagnostic device.**

</div>

\---

## Overview

This project explores the use of artificial intelligence to classify patterns associated with **sickle cell disease (SCD)** using two independently developed forms of evidence:

1. **Structured clinical and hematological data**, evaluated through Screening and Extended machine-learning models.
2. **Microscopic blood-smear images**, evaluated using a deep-learning image classifier.

The prototype makes these methods accessible through one web application. An **Evidence Dashboard** presents their findings side by side, identifies which analyses are available, and provides a downloadable research summary.

**The models do not combine their scores.** The clinical and image datasets were not linked at patient level; consequently, the dashboard does not produce a multimodal diagnosis or a combined disease-risk estimate.

### Research context

**Project:** *Early Detection and Risk Prediction of Sickle Cell Disease in Oman Using AI-Based Models: A Smart Healthcare Initiative*

**Institution:** Middle East College, Oman  
**Project type:** TRC undergraduate research project  
**Application framework:** Python and Streamlit

The current implemented scope is **SCD-related classification and research demonstration**. Prediction of future complications, such as vaso-occlusive crises or organ damage, is **not implemented** because a separately validated model using longitudinal outcomes is unavailable.

## Features

|Application section|Main capabilities|
|-|-|
|**Clinical Analysis**|Enter clinical measurements, family history and symptoms; select Screening, Extended or Auto mode; view classification, model score and global feature importance.|
|**Blood-Smear Analysis**|Upload a microscopic image; view image-level classification, score and model threshold; explore descriptive image quality, brightness/blur sensitivity and an optional occlusion map.|
|**Evidence Dashboard**|View the availability and results of each independent pathway; download a session-level research summary without entered clinical values or image contents.|
|**Research Information**|Review the model choices, scientific boundaries and data-handling approach.|

### Clinical input pathways

* **Screening:** Uses **10 clinical features**, without HbS%.
* **Extended:** Uses **11 features**, including hemoglobin electrophoresis HbS%.
* **Auto:** Runs Extended when a valid HbS% value is supplied; otherwise runs Screening. When Extended is available, Screening results are also shown for a methodological comparison.

Required information includes age in months, parental sickle-cell-trait status, family history, five symptom/history indicators and hemoglobin concentration. The Extended pathway additionally requires HbS%.

Missing information is kept distinct from a **No** response. The application does not guess or automatically fill in a missing HbS% value.

### Microscopic image pathway

Supported image types are **JPG/JPEG, PNG, BMP and TIFF**, with a maximum file size of **10 MB**. Image dimensions are also validated. Accepted images are converted to RGB and resized to **224 × 224 pixels**, preserving aspect ratio through black padding.

Descriptive image-quality values and controlled brightness/blur comparisons are included for research exploration. They are **not validated clinical image-acceptance tests**.

## Models and methodology

|Pathway|Selected model|Key detail|
|-|-|-|
|Clinical Screening|Random Forest + SMOTENC|10 input features; selected provisionally from the corrected sensitivity study.|
|Clinical Extended|Random Forest + SMOTENC|11 input features, including HbS%; selected provisionally from the corrected sensitivity study.|
|Microscopic images|EfficientNetB0|Selected by validation F1-score; positive-class threshold **0.30**.|

The clinical pipelines retain their saved preprocessing steps and feature order. The image model retains its original preprocessing behavior, including normalization within the saved model.

The image pathway also reports whether a score lies in a **validation-defined, exploratory review band**. This is a simulated review rule, **not** a calibrated uncertainty estimate or a medical referral recommendation.

The **Extended** pathway uses HbS%, a measurement related to confirmatory laboratory assessment; it should not be described as entirely pre-confirmatory screening.

## Project structure

```text
.
├── app.py                         # Streamlit interface
├── requirements.txt               # Research environment dependencies
├── .streamlit/
│   └── config.toml                # Streamlit appearance settings
├── scd\_app/
│   ├── config.py                   # Feature schemas and model paths
│   ├── clinical.py                 # Clinical validation and inference
│   ├── image\_analysis.py           # Image validation and inference
│   └── reporting.py                # Evidence summaries and export
├── models/
│   ├── clinical\_screening\_smotenc.joblib
│   ├── clinical\_extended\_smotenc.joblib
│   └── image\_efficientnetb0.keras
├── reference/                      # Research metadata and aggregate evaluations
├── tests/                          # Automated tests
├── tools/                          # Preflight and reproduction checks
├── docs/
│   ├── VALIDATION\_NOTES.md
│   └── USABILITY\_TEST\_PLAN.md
└── README.md
```

> \*\*Model-file note:\*\* The complete prototype package includes the three selected trained models. The source-code-only package does not. Keep the `models/` directory populated before running the application.

## Getting started

### Requirements

* **Python 3.13** (recommended for compatibility with the research artifacts)
* A terminal (PowerShell on Windows)
* The complete project files, including the trained models
* Internet access for the initial installation of dependencies

The clinical models were exported with **scikit-learn 1.6.1** and **imbalanced-learn 0.14.2**. The project pins these versions because loading persisted models with incompatible library versions can fail.

### 1\. Download and extract the project

Download the complete prototype package and extract it. Open a terminal **inside the folder containing `app.py` and `requirements.txt`**.

### 2\. Create a virtual environment (Windows PowerShell)

```powershell
python --version
python -m venv .venv
```

Activate it:

```powershell
.\\.venv\\Scripts\\Activate.ps1
```

If PowerShell blocks activation, run the following in the **same terminal**, then retry activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\\.venv\\Scripts\\Activate.ps1
```

This execution-policy change applies only to the current PowerShell process.

**Alternative:** Activation is not required. You can run Python directly from `.venv\\Scripts\\python.exe` instead.

### 3\. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4\. Check the installation

```powershell
python -m pytest -q tests
python tools/preflight.py
```

The tests check selected validation and reporting behaviors. The preflight script checks the availability and compatibility of the saved models. A passing unit-test run alone does not confirm full deployment readiness.

### 5\. Start the app

```powershell
python -m streamlit run app.py
```

Open the local URL shown by Streamlit, typically **http://localhost:8501**.

<details>
<summary><strong>macOS / Linux setup</strong></summary>

Use an installed Python 3.13 interpreter:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q tests
python tools/preflight.py
python -m streamlit run app.py
```

</details>

## How to use the prototype

1. **Clinical Analysis:** Enter the required clinical information, select a mode and submit the form.
2. **Blood-Smear Analysis:** Upload a suitable research image and run the image classifier. Optional image-quality and occlusion analyses can be opened after classification.
3. **Evidence Dashboard:** Review whichever independent results are available and download the research summary.
4. **Research Information:** Read the model descriptions and interpretation limits before drawing conclusions.

**Use synthetic, non-identifiable or appropriately approved de-identified examples for demonstrations.**

## Responsible use and limitations

* **Not for diagnosis or clinical decision-making:** The application demonstrates research classifiers, not approved medical devices.
* **Separate evidence:** Clinical and image outputs are displayed independently and are never fused into one probability or diagnosis.
* **No validated future-risk prediction:** The application does not predict vaso-occlusive crises, organ damage or other future complications.
* **Internal research evaluation:** The studies do not establish external clinical validation in Oman; patient-independent validation of the microscopy data is not established.
* **Scores are not personal disease risks:** The displayed model scores have not been established as calibrated clinical probabilities.
* **Explanations are exploratory:** Feature importance and image occlusion maps do not prove medically correct reasoning.
* **Data handling:** The application does not implement a database or intentionally save uploaded images and entered clinical values to disk. Data remains in the active Streamlit session, but hosting infrastructure may process requests and logs. **Do not upload identifiable patient information to a public deployment.**

## Documentation

* [Model verification and validation status](docs/VALIDATION_NOTES.md)
* [Usability-testing plan](docs/USABILITY_TEST_PLAN.md)

## Acknowledgment

Developed for an undergraduate research project at **Middle East College, Oman**, under the TRC research initiative. The prototype supports investigation into transparent, availability-aware AI analysis of clinical measurements and microscopic images.

\---

<div align="center">

**Research demonstration only · No patient-level multimodal diagnosis · No clinical deployment claim**

</div>

