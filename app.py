"""Streamlit front end for the TRC SCD research demonstration."""
import hashlib
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image

from scd_app.config import (
    CLINICAL_METADATA, IMAGE_CONFIG, IMAGE_DECISION, RESEARCH_NOTICE,
    FIELD_LABELS, BINARY_FIELDS,
)
from scd_app.clinical import (
    parse_clinical_inputs, predict_clinical, global_feature_importance,
    ModelLoadError,
)
from scd_app.image_analysis import (
    inspect_image, image_descriptors, classify_image, quality_sensitivity,
    occlusion_sensitivity, ImageInputError,
)
from scd_app.reporting import (
    evidence_availability, build_research_report,
)

st.set_page_config(
    page_title="SCD | AI Research Prototype",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
  .block-container { max-width: 1120px; padding-top: 1.7rem; }
  h1,h2,h3 { color: #17334d; letter-spacing: -.018em; }
  h1 { font-weight: 670; }
  div[data-testid="stMetric"] { background:#f2f7f8; border:1px solid #dce8eb;
      border-radius:10px; padding:12px; }
  div[data-testid="stVerticalBlockBorderWrapper"] { border-radius:11px; }
  .research-tag { color:#566b78; font-size:.89rem; margin-top:-7px; }
  .research-footnote { color:#5a6975; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)

st.title("Sickle Cell Disease | AI Research Prototype")
st.markdown(
    '<div class="research-tag">Availability-aware clinical and blood-smear image analysis</div>',
    unsafe_allow_html=True,
)
st.info(RESEARCH_NOTICE, icon="ℹ️")

if "clinical_output" not in st.session_state:
    st.session_state["clinical_output"] = None
if "image_output" not in st.session_state:
    st.session_state["image_output"] = None

tab_clinical, tab_image, tab_evidence, tab_about = st.tabs([
    "Clinical analysis", "Blood-smear analysis", "Evidence dashboard", "Research information"
])

def display_model_result(result):
    label = result["class_label"]
    st.markdown(f"**Dataset classification:** {label}")
    left, right = st.columns(2)
    with left:
        st.metric("Positive-class model score", f"{result['model_score']:.3f}")
    with right:
        st.metric("Decision threshold", f"{result['decision_threshold']:.2f}")
    st.caption(result["score_note"])

with tab_clinical:
    st.subheader("Clinical-data classification")
    st.write(
        "This form uses the exact features from the trained clinical pipelines. "
        "The Screening pathway does not use HbS%. The Extended pathway requires it."
    )
    with st.form("clinical_form", clear_on_submit=False):
        mode = st.radio(
            "Analysis mode",
            ["Auto", "Screening", "Extended"],
            horizontal=True,
            help="Auto uses Extended when HbS% is entered; otherwise it uses Screening.",
        )

        st.markdown("#### Demographic and hematological information")
        col_age, col_hb, col_hbs = st.columns(3)
        with col_age:
            age = st.text_input("Age (months)", placeholder="Enter age", key="clinical_age")
        with col_hb:
            hb = st.text_input("Hemoglobin (g/dL)", placeholder="Enter measurement", key="clinical_hb")
        with col_hbs:
            hbs = st.text_input(
                "HbS percentage (%)",
                placeholder="Leave empty if unavailable",
                key="clinical_hbs",
                help="Available for Extended analysis only. Do not estimate a missing value.",
            )

        st.markdown("#### Family and hereditary information")
        family_inputs = {}
        cols = st.columns(3)
        for index, field in enumerate(BINARY_FIELDS[:3]):
            with cols[index]:
                family_inputs[field] = st.selectbox(
                    FIELD_LABELS[field],
                    ["Not provided", "No", "Yes"],
                    key="clinical_" + field,
                )

        st.markdown("#### Symptoms and history")
        symptom_inputs = {}
        cols = st.columns(3)
        for index, field in enumerate(BINARY_FIELDS[3:]):
            with cols[index % 3]:
                symptom_inputs[field] = st.selectbox(
                    FIELD_LABELS[field],
                    ["Not provided", "No", "Yes"],
                    key="clinical_" + field,
                )

        submitted = st.form_submit_button("Run clinical analysis", type="primary")

    if submitted:
        raw = {"Age_Months": age, "Hemoglobin_g_dL": hb,
               "Hb_Electrophoresis_HbS_Percentage": hbs}
        for field, answer in {**family_inputs, **symptom_inputs}.items():
            raw[field] = None if answer == "Not provided" else answer
        check = parse_clinical_inputs(raw, mode=mode)
        st.session_state["clinical_output"] = None
        if check["errors"]:
            for problem in check["errors"]:
                st.error(problem)
        else:
            try:
                with st.spinner("Applying saved clinical research models..."):
                    result_screening = (
                        predict_clinical("Screening", check["values"])
                        if check["mode"] in ("Screening", "Extended")
                        else None
                    )
                    result_extended = (
                        predict_clinical("Extended", check["values"])
                        if check["mode"] == "Extended"
                        else None
                    )
                st.session_state["clinical_output"] = {
                    "screening": result_screening,
                    "extended": result_extended,
                    "input_count": check["provided_count"],
                    "hbs_provided": check["has_hbs"],
                    "notes": check["notes"],
                }
            except (ModelLoadError, RuntimeError, ValueError) as exc:
                st.error(f"Clinical model inference unavailable: {exc}")

    clinical = st.session_state["clinical_output"]
    if clinical:
        st.divider()
        st.subheader("Clinical research results")
        output_cols = st.columns(2) if clinical.get("extended") else [st.container()]
        with output_cols[0]:
            if clinical.get("screening"):
                st.markdown("##### Screening — without HbS%")
                display_model_result(clinical["screening"])
                with st.expander("Global model feature importance"):
                    try:
                        table = global_feature_importance("Screening")
                        st.dataframe(table, hide_index=True, use_container_width=True)
                        st.caption(
                            "Global model-level association, not an explanation of the "
                            "individual result or evidence of causation."
                        )
                    except Exception as exc:
                        st.warning(f"Importance values could not be displayed: {exc}")
        if clinical.get("extended"):
            with output_cols[1]:
                st.markdown("##### Extended — including HbS%")
                display_model_result(clinical["extended"])
                with st.expander("Global model feature importance"):
                    try:
                        st.dataframe(
                            global_feature_importance("Extended"),
                            hide_index=True, use_container_width=True,
                        )
                        st.caption(
                            "The HbS% predictor can overlap with confirmatory "
                            "laboratory assessment; the output is not pre-confirmatory screening."
                        )
                    except Exception as exc:
                        st.warning(f"Importance values could not be displayed: {exc}")
        if clinical.get("extended"):
            st.caption(
                "Both clinical models receive the same basic features, but differ in their "
                "training and HbS% availability. A difference in scores is not a causal effect."
            )
        for note in clinical.get("notes", []):
            st.warning(note)

with tab_image:
    st.subheader("Microscopic blood-smear analysis")
    st.write(
        "Upload a microscopic blood-smear image for independent image-level classification. "
        "The selected classifier is EfficientNetB0."
    )
    upload = st.file_uploader(
        "Blood-smear image (JPG, PNG, BMP or TIFF, up to 10 MB)",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        key="smear_upload",
    )

    current_bytes = upload.getvalue() if upload else None
    upload_sig = hashlib.sha256(current_bytes).hexdigest() if current_bytes else None
    if st.session_state.get("last_upload_hash") != upload_sig:
        st.session_state["image_output"] = None
        st.session_state["last_upload_hash"] = upload_sig

    opened_image = None
    image_info = None
    if current_bytes:
        try:
            opened_image, image_info = inspect_image(current_bytes)
            st.image(opened_image, caption="Uploaded microscopic image", width=380)
            st.caption(
                f"Format: {image_info['format']} · "
                f"Resolution: {image_info['width']} × {image_info['height']}"
            )
        except ImageInputError as exc:
            st.error(str(exc))

    run_image = st.button(
        "Classify image", type="primary",
        disabled=opened_image is None,
    )
    if run_image and opened_image is not None:
        st.session_state["image_output"] = None
        try:
            with st.spinner("Applying saved EfficientNetB0 model..."):
                inference = classify_image(opened_image)
            descriptors = image_descriptors(opened_image)
            st.session_state["image_output"] = {
                "result": inference,
                "descriptors": descriptors,
                "notes": [],
            }
        except (RuntimeError, FileNotFoundError, ValueError) as exc:
            st.error(f"Image inference unavailable: {exc}")

    image_state = st.session_state["image_output"]
    if image_state:
        st.divider()
        st.subheader("Image research result")
        display_model_result(image_state["result"])
        if image_state["result"]["review_band_flag"]:
            st.warning(
                "The model score falls within the validation-defined review band. "
                "This is a simulated manual-review rule, not a validated uncertainty estimate."
            )
        else:
            st.caption(
                "Outside the simulated review band. This does not establish certainty "
                "or clinical suitability."
            )
        with st.expander("Image quality descriptors (descriptive only)"):
            descriptors = image_state["descriptors"]
            st.write(
                f"Mean brightness: {descriptors['mean_brightness']:.1f} / 255  \n"
                f"Grayscale standard deviation: {descriptors['grayscale_std']:.1f}"
            )
            st.caption(
                "No image-quality acceptance threshold has been clinically validated; "
                "these measurements do not determine whether an image is usable."
            )

        if opened_image is not None:
            col_quality, col_occlusion = st.columns(2)
            with col_quality:
                if st.button("Compare brightness and blur effects"):
                    try:
                        with st.spinner("Evaluating controlled image changes..."):
                            data = quality_sensitivity(opened_image)
                        st.dataframe(
                            pd.DataFrame(data).style.format(
                                {"Positive-class score": "{:.3f}"}
                            ),
                            hide_index=True, use_container_width=True,
                        )
                        st.caption(
                            "Exploratory single-image sensitivity only. "
                            "The classification threshold remains fixed."
                        )
                    except Exception as exc:
                        st.error(f"Unable to run sensitivity analysis: {exc}")
            with col_occlusion:
                if st.button("Show exploratory occlusion map"):
                    try:
                        import matplotlib.pyplot as plt
                        import numpy as np
                        from scd_app.image_analysis import prepare_image
                        with st.spinner("Evaluating masked image regions..."):
                            heat = occlusion_sensitivity(opened_image, grid=5)
                        fig, ax = plt.subplots(figsize=(5, 4))
                        ax.imshow(prepare_image(opened_image).astype(np.uint8))
                        img = ax.imshow(
                            heat, cmap="coolwarm", alpha=0.42,
                            extent=(0, 224, 224, 0), interpolation="nearest",
                        )
                        ax.axis("off")
                        fig.colorbar(img, ax=ax, fraction=0.045, pad=0.03)
                        st.pyplot(fig, clear_figure=True)
                        plt.close(fig)
                        st.caption(
                            "Masked regions that change the model score are highlighted. "
                            "This does not prove medically correct reasoning."
                        )
                    except Exception as exc:
                        st.error(f"Unable to generate occlusion map: {exc}")

with tab_evidence:
    st.subheader("Evidence availability and independent findings")
    clinical = st.session_state["clinical_output"]
    image_state = st.session_state["image_output"]
    availability = evidence_availability(clinical, image_state)
    summaries = [
        ("Clinical Screening", availability["clinical_screening_available"]),
        ("Clinical Extended", availability["clinical_extended_available"]),
        ("Blood-smear image", availability["blood_smear_available"]),
    ]
    status_cols = st.columns(3)
    for (title, is_ready), column in zip(summaries, status_cols):
        with column:
            st.metric(title, "Analysed" if is_ready else "Not analysed")
    st.caption(
        "An unavailable pathway indicates missing input or an analysis not yet run; "
        "it must not be interpreted as a negative medical finding."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("#### Clinical evidence")
        if clinical:
            if clinical.get("screening"):
                st.markdown("**Screening**")
                display_model_result(clinical["screening"])
            if clinical.get("extended"):
                st.markdown("**Extended**")
                display_model_result(clinical["extended"])
        else:
            st.info("No clinical analysis has been submitted in this session.")
    with right:
        st.markdown("#### Microscopic image evidence")
        if image_state and image_state.get("result"):
            display_model_result(image_state["result"])
            if image_state["result"]["review_band_flag"]:
                st.caption("Exploratory review-band flag: Yes")
        else:
            st.info("No microscopic image has been analysed in this session.")

    st.markdown("#### Evidence completeness")
    st.write(
        f"Clinical fields supplied: {availability['clinical_input_count']} "
        f"· HbS% supplied: {'Yes' if availability['hbs_provided'] else 'No'}"
    )
    st.warning(
        "The clinical and image classifiers were developed from separate, unpaired "
        "datasets. Results are displayed together for research comparison only; "
        "the application does not calculate a joint diagnostic score."
    )
    report = build_research_report(clinical, image_state)
    st.download_button(
        "Download research session summary (.md)",
        data=report.encode("utf-8"),
        file_name="SCD_Research_Evidence_Summary.md",
        mime="text/markdown",
    )
    st.caption(
        "The downloaded summary excludes individual clinical inputs, image data "
        "and patient identifiers. No database or permanent input storage is used."
    )

with tab_about:
    st.subheader("Study and model information")
    st.write(
        "This application presents three independently trained research classifiers "
        "through two input pathways. No model is retrained by the application."
    )
    st.markdown("**Clinical models**")
    st.write(
        "Random Forest with SMOTENC for Screening (10 clinical inputs) and "
        "Extended (11 inputs including HbS%). Clinical selection is provisional "
        "and based on training-only cross-validation."
    )
    st.markdown("**Blood-smear model**")
    st.write(
        "EfficientNetB0 was selected using validation F1-score, with recall "
        "as the tie-breaker. Its threshold is 0.30. The image model classifies "
        "visible image morphology, not patient-level SCD status."
    )
    st.markdown("**What the project does not predict**")
    st.write(
        "No future vaso-occlusive crisis, organ damage or other complication "
        "outcome is predicted. No patient-level fusion or external clinical "
        "validation is claimed."
    )
    st.markdown("**Data handling**")
    st.write(
        "No names, contact information or patient identifiers are requested. "
        "Inputs remain within the active Streamlit session. Uploaded images "
        "are analysed in memory, and no database, upload log or persistence "
        "of user-supplied images is implemented."
    )
    st.caption(
        "Do not use live identifiable patient data on a publicly accessible deployment. "
        "Use supervised, de-identified demonstration examples."
    )
    st.markdown("**Research references**")
    st.write(
        "Clinical sensitivity experiment, image model-comparison experiment, "
        "and the TRC undergraduate research proposal."
    )
