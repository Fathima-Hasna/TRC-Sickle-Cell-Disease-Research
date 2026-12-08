"""Evidence availability and exportable research-only summaries."""
from datetime import datetime, timezone
from .config import RESEARCH_NOTICE

def evidence_availability(clinical=None, image=None):
    clinical = clinical or {}
    image = image or {}
    return {
        "clinical_screening_available": bool(clinical.get("screening")),
        "clinical_extended_available": bool(clinical.get("extended")),
        "blood_smear_available": bool(image.get("result")),
        "hbs_provided": bool(clinical.get("hbs_provided")),
        "clinical_input_count": int(clinical.get("input_count", 0)),
        "image_review_band": bool((image.get("result") or {}).get("review_band_flag")),
    }

def format_result_markdown(result):
    return (
        f"**Model:** {result['model_name']}  \n"
        f"**Predicted dataset class:** {result['class_label']}  \n"
        f"**Positive-class model score:** {result['model_score']:.4f}  \n"
        f"**Decision threshold:** {result['decision_threshold']:.2f}  \n"
        f"*{result['score_note']}*"
    )

def build_research_report(clinical=None, image=None):
    """Generate only results and methods; never include patient inputs or image bytes."""
    state = evidence_availability(clinical, image)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# SCD Research Prototype — Session Evidence Summary",
        f"Generated: {now}",
        "",
        "**Status:** Research demonstration only; not a medical report.",
        "",
        "## Evidence availability",
        f"- Clinical Screening analysis: {'Available' if state['clinical_screening_available'] else 'Not run'}",
        f"- Clinical Extended analysis: {'Available' if state['clinical_extended_available'] else 'Not run'}",
        f"- Blood-smear image analysis: {'Available' if state['blood_smear_available'] else 'Not run'}",
        f"- HbS% provided: {'Yes' if state['hbs_provided'] else 'No'}",
        "",
    ]
    for key, title in [("screening","Clinical Screening result"),
                       ("extended","Clinical Extended result")]:
        result = (clinical or {}).get(key)
        if result:
            lines += [f"## {title}", format_result_markdown(result), ""]
    result = (image or {}).get("result")
    if result:
        lines += [
            "## Microscopic image result",
            format_result_markdown(result),
            f"- In the exploratory threshold-review band: {'Yes' if result['review_band_flag'] else 'No'}",
            "- Review-band status is a validation-data simulation, not a clinically validated uncertainty estimate.",
            "",
        ]
    warnings = list((clinical or {}).get("notes", [])) + list((image or {}).get("notes", []))
    if warnings:
        lines += ["## Warnings and limitations"] + [f"- {x}" for x in warnings] + [""]
    lines += [
        "## Research interpretation",
        "- Clinical and image models were developed from separate, unpaired datasets.",
        "- The dashboard does not calculate a combined diagnosis or disease-risk score.",
        "- The Extended clinical input includes HbS% from electrophoresis and must not be described as pre-confirmatory screening.",
        "- The models do not predict future vaso-occlusive crises, organ damage or other complications.",
        "- Scores have not been established as clinically calibrated probabilities.",
        "- Internal dataset performance is not evidence of clinical validity in Oman or other populations.",
        "",
        "## General disclaimer",
        RESEARCH_NOTICE,
        "",
        "This report intentionally excludes patient identifiers, individual clinical input values and uploaded image files.",
    ]
    return "\n".join(lines) + "\n"
