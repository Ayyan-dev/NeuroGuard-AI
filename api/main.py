from pathlib import Path
import sys
import shutil
import uuid
import math
import traceback

import numpy as np

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from api.database import SessionLocal
from api.models import Patient, Analysis


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INFERENCE_DIR = PROJECT_ROOT / "scripts" / "inference"

if str(INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(INFERENCE_DIR))


# =============================================================================
# IMPORT REAL NEUROGUARD PIPELINE
# =============================================================================

from run_new_patient_inference import (
    extract_mri_features_from_raw_nifti,
    run_new_patient_inference,
    save_report,
)


# =============================================================================
# FASTAPI APPLICATION
# =============================================================================

app = FastAPI(
    title="NeuroGuard AI API",
    version="2.2.0",
    description=(
        "FastAPI bridge between the NeuroGuard React clinical workstation "
        "and the real frozen NeuroGuard inference pipeline."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# DIRECTORIES
# =============================================================================

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

GRADCAM_DIR = PROJECT_ROOT / "data" / "processed" / "neuroguard_gradcam"
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

app.mount(
    "/gradcam",
    StaticFiles(directory=str(GRADCAM_DIR)),
    name="gradcam",
)


# =============================================================================
# HELPERS
# =============================================================================

def optional_float(value):
    if value is None:
        return None

    value = str(value).strip()
    if value == "":
        return None

    try:
        return float(value)
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail=f"Expected numeric value but received: {value}",
        )


def optional_string(value):
    if value is None:
        return None

    value = str(value).strip()
    return value if value else None


def optional_binary(value):
    """Map Yes/No/Unknown form values to 1.0/0.0/None."""
    if value is None:
        return None

    value = str(value).strip().lower()

    if value in {"", "unknown", "na", "n/a", "none", "null"}:
        return None

    if value in {"true", "1", "yes", "y"}:
        return 1.0

    if value in {"false", "0", "no", "n"}:
        return 0.0

    raise HTTPException(
        status_code=422,
        detail=f"Expected Yes/No/Unknown value but received: {value}",
    )


def validate_optional_range(label, value, minimum=None, maximum=None):
    numeric = optional_float(value)

    if numeric is None:
        return None

    if minimum is not None and numeric < minimum:
        raise HTTPException(
            status_code=422,
            detail=f"{label} must be at least {minimum}.",
        )

    if maximum is not None and numeric > maximum:
        raise HTTPException(
            status_code=422,
            detail=f"{label} must be at most {maximum}.",
        )

    return numeric


def normalize_gender(value):
    if value is None:
        return None

    value = str(value).strip().lower()
    if value == "":
        return None
    if value == "male":
        return 1.0
    if value == "female":
        return 2.0

    raise HTTPException(
        status_code=422,
        detail="Gender must be Male, Female, or left blank.",
    )


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None

    return value


def confidence_percent(value):
    if value is None:
        return 0.0
    return round(float(value) * 100.0, 2)


# =============================================================================
# POSTGRESQL PERSISTENCE
# =============================================================================

def save_analysis_to_database(
    *,
    patient_id,
    age_value,
    gender,
    education_value,
    race,
    ethnicity,
    marital_status,
    original_mri_name,
    clinical_note,
    clinical_input,
    report,
):
    """Save a successfully completed NeuroGuard analysis to PostgreSQL."""
    final_result = report.get("final_result", {})
    mri_agent = report.get("mri_agent", {})
    clinical_agent = report.get("clinical_agent", {})
    genetic_agent = report.get("genetic_risk_agent", {})

    safe_report = json_safe(report)
    safe_clinical_input = json_safe(clinical_input)

    risk_input = {
        "genotype": genetic_agent.get("genotype"),
        "family_history": genetic_agent.get("family_history", {}),
        "medical_history": genetic_agent.get("medical_history", {}),
        "risk_level": genetic_agent.get("risk_level"),
        "risk_score": genetic_agent.get("risk_score"),
        "risk_flags": genetic_agent.get("risk_flags", []),
    }

    with SessionLocal() as db:
        try:
            patient = db.scalar(
                select(Patient).where(Patient.patient_id == patient_id)
            )

            if patient is None:
                patient = Patient(patient_id=patient_id)
                db.add(patient)
                db.flush()

            patient.age = age_value
            patient.gender = optional_string(gender)
            patient.education = education_value
            patient.race = optional_string(race)
            patient.ethnicity = optional_string(ethnicity)
            patient.marital_status = optional_string(marital_status)

            analysis = Analysis(
                patient=patient,
                analysis_status="COMPLETED",
                mri_filename=original_mri_name,
                clinical_note=optional_string(clinical_note),
                clinical_input=safe_clinical_input,
                risk_input=json_safe(risk_input),
                final_diagnosis=final_result.get("prediction"),
                final_confidence=final_result.get("confidence"),
                decision_policy=final_result.get("policy_status"),
                requires_review=bool(final_result.get("review_required", False)),
                mri_prediction=mri_agent.get("prediction"),
                mri_confidence=mri_agent.get("confidence"),
                clinical_prediction=clinical_agent.get("prediction"),
                clinical_confidence=clinical_agent.get("confidence"),
                full_report=safe_report,
            )

            db.add(analysis)
            db.commit()
            db.refresh(analysis)

            return {
                "saved": True,
                "analysis_id": analysis.id,
                "patient_database_id": patient.id,
            }

        except SQLAlchemyError:
            db.rollback()
            raise


# =============================================================================
# FRONTEND RESPONSE BUILDER
# =============================================================================

def build_frontend_response(report):
    mri = report.get("mri_agent", {})
    clinical = report.get("clinical_agent", {})
    genetic = report.get("genetic_risk_agent", {})
    nlp = report.get("clinical_nlp_agent", {})
    decision = report.get("decision_agent", {})
    xai = report.get("explainability_agent", {})
    gradcam = report.get("gradcam_agent", {})
    rag = report.get("medical_literature_agent", {})
    final_result = report.get("final_result", {})

    gradcam_result = gradcam.get("result", {})
    gradcam_outputs = gradcam_result.get("outputs", {})
    gradcam_patient_id = gradcam_result.get("patient_id") or report.get("patient_id")

    gradcam_urls = {}
    if gradcam_patient_id:
        if gradcam_outputs.get("axial_overlay"):
            gradcam_urls["axial"] = f"/gradcam/{gradcam_patient_id}/axial_gradcam.png"
        if gradcam_outputs.get("coronal_overlay"):
            gradcam_urls["coronal"] = f"/gradcam/{gradcam_patient_id}/coronal_gradcam.png"
        if gradcam_outputs.get("sagittal_overlay"):
            gradcam_urls["sagittal"] = f"/gradcam/{gradcam_patient_id}/sagittal_gradcam.png"

    response = {
        "success": True,
        "mode": "real_neuroguard_inference",
        "patient_id": report.get("patient_id"),
        "message": "Real NeuroGuard inference completed successfully.",
        "result": {
            "final_prediction": final_result.get("prediction"),
            "final_confidence": confidence_percent(final_result.get("confidence")),
            "review_required": bool(final_result.get("review_required", False)),
            "decision_policy": final_result.get("policy_status"),
            "decision_reason": decision.get("reason"),
            "review_threshold": decision.get("review_threshold"),
            "mri": {
                "status": mri.get("status"),
                "prediction": mri.get("prediction"),
                "confidence": confidence_percent(mri.get("confidence")),
                "probabilities": {
                    key: confidence_percent(value)
                    for key, value in mri.get("probabilities", {}).items()
                },
                "features": mri.get("features", {}),
            },
            "clinical": {
                "status": clinical.get("status"),
                "prediction": clinical.get("prediction"),
                "confidence": confidence_percent(clinical.get("confidence")),
                "probabilities": {
                    key: confidence_percent(value)
                    for key, value in clinical.get("probabilities", {}).items()
                },
                "input_features": clinical.get("input_features", {}),
            },
            "risk": {
                "status": genetic.get("status"),
                "level": genetic.get("risk_level"),
                "score": genetic.get("risk_score"),
                "flags": genetic.get("risk_flags", []),
                "genotype": genetic.get("genotype"),
                "score_components": genetic.get("score_components", {}),
                "family_history": genetic.get("family_history", {}),
                "medical_history": genetic.get("medical_history", {}),
                "warning": genetic.get("warning"),
            },
            "nlp": {
                "status": nlp.get("status"),
                "level": nlp.get("evidence_level"),
                "score": nlp.get("evidence_score"),
                "positive_categories": nlp.get("positive_categories", []),
                "summary": nlp.get("summary"),
                "findings": nlp.get("findings", {}),
                "warning": nlp.get("warning"),
                "result": nlp,
            },
            "xai": xai,
            "gradcam": {
                **gradcam,
                "image_urls": gradcam_urls,
            },
            "rag": rag,
        },
        "full_report": report,
    }

    return json_safe(response)


# =============================================================================
# ROOT / HEALTH
# =============================================================================

@app.get("/")
def root():
    return {
        "name": "NeuroGuard AI API",
        "status": "running",
        "mode": "real_inference",
        "message": "NeuroGuard backend is connected to the real inference pipeline.",
    }


@app.get("/health")
def health():
    inference_file = INFERENCE_DIR / "run_new_patient_inference.py"

    return {
        "status": "ok",
        "api": "NeuroGuard AI",
        "mode": "real_inference",
        "project_root": str(PROJECT_ROOT),
        "inference_module": str(inference_file),
        "inference_module_exists": inference_file.exists(),
        "gradcam_directory": str(GRADCAM_DIR),
        "gradcam_directory_exists": GRADCAM_DIR.exists(),
    }


# =============================================================================
# REAL NEUROGUARD ANALYSIS
# =============================================================================

@app.post("/api/analyze")
async def analyze_patient(
    # Patient / demographics
    patient_id: str = Form(...),
    age: str = Form(""),
    gender: str = Form(""),
    education: str = Form(""),
    race: str = Form(""),
    ethnicity: str = Form(""),
    marital_status: str = Form(""),

    # Clinical
    mmse: str = Form(""),
    cdglobal: str = Form(""),
    cdrsb: str = Form(""),
    faq: str = Form(""),
    adas_total: str = Form(""),
    adas13: str = Form(""),

    # Genetic
    apoe: str = Form(""),

    # Family history: yes / no / unknown
    family_mother: str = Form("unknown"),
    family_father: str = Form("unknown"),
    family_sibling: str = Form("unknown"),

    # Medical history: yes / no / unknown
    cardiovascular: str = Form("unknown"),
    endocrine: str = Form("unknown"),
    neurological: str = Form("unknown"),
    head_injury: str = Form("unknown"),
    psychiatric: str = Form("unknown"),

    # NLP
    clinical_note: str = Form(""),

    # MRI
    mri_file: UploadFile | None = File(None),
):
    # -------------------------------------------------------------------------
    # Patient ID
    # -------------------------------------------------------------------------
    patient_id = patient_id.strip()
    if not patient_id:
        raise HTTPException(status_code=422, detail="Patient ID is required.")

    # -------------------------------------------------------------------------
    # Validate optional numeric fields BEFORE MRI processing
    # -------------------------------------------------------------------------
    age_value = validate_optional_range("Age", age, 18, 120)
    education_value = validate_optional_range("Years of education", education, 0, 30)
    mmse_value = validate_optional_range("MMSE score", mmse, 0, 30)
    cdrsb_value = validate_optional_range("CDR Sum of Boxes", cdrsb, 0, 18)
    faq_value = validate_optional_range("FAQ total", faq, 0, 30)
    adas_total_value = validate_optional_range("ADAS total score", adas_total, 0, None)
    adas13_value = validate_optional_range("ADAS-13 score", adas13, 0, None)

    cdglobal_value = optional_float(cdglobal)
    if cdglobal_value is not None and cdglobal_value not in {0.0, 0.5, 1.0, 2.0, 3.0}:
        raise HTTPException(
            status_code=422,
            detail="CDR Global must be one of 0, 0.5, 1, 2 or 3.",
        )

    # Validate categorical/binary fields early
    gender_value = normalize_gender(gender)
    family_mother_value = optional_binary(family_mother)
    family_father_value = optional_binary(family_father)
    family_sibling_value = optional_binary(family_sibling)
    cardiovascular_value = optional_binary(cardiovascular)
    endocrine_value = optional_binary(endocrine)
    neurological_value = optional_binary(neurological)
    head_injury_value = optional_binary(head_injury)
    psychiatric_value = optional_binary(psychiatric)

    # -------------------------------------------------------------------------
    # MRI validation
    # -------------------------------------------------------------------------
    if mri_file is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "A structural MRI file is required for real NeuroGuard inference. "
                "Upload a .nii or .nii.gz file."
            ),
        )

    original_name = mri_file.filename or "uploaded_mri.nii.gz"
    lower_name = original_name.lower()

    if not (lower_name.endswith(".nii") or lower_name.endswith(".nii.gz")):
        raise HTTPException(
            status_code=422,
            detail="MRI must be a NIfTI file ending in .nii or .nii.gz.",
        )

    # -------------------------------------------------------------------------
    # Save MRI
    # -------------------------------------------------------------------------
    safe_patient_id = (
        patient_id.replace("/", "_").replace("\\", "_").replace(" ", "_")
    )
    patient_upload_dir = UPLOAD_DIR / safe_patient_id
    patient_upload_dir.mkdir(parents=True, exist_ok=True)

    unique_name = f"{uuid.uuid4().hex}_{Path(original_name).name}"
    saved_mri_path = patient_upload_dir / unique_name

    try:
        with open(saved_mri_path, "wb") as destination:
            shutil.copyfileobj(mri_file.file, destination)
    finally:
        await mri_file.close()

    # -------------------------------------------------------------------------
    # Build clinical input expected by frozen model
    # -------------------------------------------------------------------------
    clinical_input = {
        "MMSCORE": mmse_value,
        "CDGLOBAL": cdglobal_value,
        "CDRSB": cdrsb_value,
        "PTEDUCAT": education_value,
        "GENOTYPE": optional_string(apoe),
        "PTGENDER": gender_value,
        "PTRACCAT": optional_float(race),
        "PTETHCAT": optional_float(ethnicity),
        "PTMARRY": optional_float(marital_status),
        "FHQMOMAD": family_mother_value,
        "FHQDADAD": family_father_value,
        "FHQSIB": family_sibling_value,
        "MH4CARD": cardiovascular_value,
        "MH9ENDO": endocrine_value,
        "MH2NEURL": neurological_value,
        "MH3HEAD": head_injury_value,
        "MHPSYCH": psychiatric_value,
    }

    # -------------------------------------------------------------------------
    # Request log
    # -------------------------------------------------------------------------
    print()
    print("=" * 100)
    print("NEUROGUARD REAL INFERENCE REQUEST")
    print("=" * 100)
    print("Patient ID:", patient_id)
    print("Raw MRI:", saved_mri_path)
    print()
    print("Clinical input:")
    for key, value in clinical_input.items():
        print(f"  {key}: {value}")
    print()
    print("Clinical note:", clinical_note if clinical_note.strip() else "[none]")
    print("=" * 100)

    # -------------------------------------------------------------------------
    # Real inference
    # -------------------------------------------------------------------------
    try:
        print()
        print("[1/3] Extracting frozen MRI features...")
        print()

        mri_features, generated_feature_path = extract_mri_features_from_raw_nifti(
            patient_id=patient_id,
            mri_path=saved_mri_path,
        )

        print()
        print("MRI feature extraction completed.")
        print("Feature file:", generated_feature_path)

        print()
        print("[2/3] Running NeuroGuard multi-agent inference...")
        print()

        report = run_new_patient_inference(
            patient_id=patient_id,
            mri_features=mri_features,
            clinical_input=clinical_input,
            clinical_note=clinical_note.strip() if clinical_note.strip() else None,
            raw_mri_path=str(saved_mri_path),
        )

        print()
        print("[3/3] Saving NeuroGuard report...")
        print()

        saved_report_path = save_report(report)

        report["api_metadata"] = {
            "raw_mri_upload": str(saved_mri_path),
            "generated_mri_features": str(generated_feature_path),
            "saved_report": str(saved_report_path),
            "additional_ui_fields": {
                "age": age_value,
                "race": optional_float(race),
                "ethnicity": optional_float(ethnicity),
                "marital_status": optional_float(marital_status),
                "faq": faq_value,
                "adas_total": adas_total_value,
                "adas13": adas13_value,
            },
        }

        print()
        print("[DB] Saving completed analysis to PostgreSQL...")

        database_record = save_analysis_to_database(
            patient_id=patient_id,
            age_value=age_value,
            gender=gender,
            education_value=education_value,
            race=race,
            ethnicity=ethnicity,
            marital_status=marital_status,
            original_mri_name=original_name,
            clinical_note=clinical_note,
            clinical_input=clinical_input,
            report=report,
        )

        report["api_metadata"]["database"] = database_record

        print("[DB] Saved analysis:", database_record["analysis_id"])

        frontend_response = build_frontend_response(report)

        print()
        print("=" * 100)
        print("NEUROGUARD REAL INFERENCE COMPLETE")
        print("=" * 100)
        print("Patient:", patient_id)
        print("Final prediction:", report["final_result"]["prediction"])
        print(
            "Confidence:",
            f"{100 * float(report['final_result']['confidence']):.1f}%",
        )
        print("Policy:", report["final_result"]["policy_status"])
        print("Review required:", report["final_result"]["review_required"])
        print("Report:", saved_report_path)
        print("=" * 100)

        return frontend_response

    except HTTPException:
        raise

    except Exception as exc:
        print()
        print("=" * 100)
        print("NEUROGUARD REAL INFERENCE ERROR")
        print("=" * 100)
        print("Error type:", type(exc).__name__)
        print("Error message:", str(exc))
        print("FULL TRACEBACK:")
        print("-" * 100)
        traceback.print_exc()
        print("-" * 100)
        print("END TRACEBACK")
        print("=" * 100)

        raise HTTPException(
            status_code=500,
            detail=f"NeuroGuard inference failed: {type(exc).__name__}: {exc}",
        )
