"""FastAPI server for MammoSense Clinical Decision Support System (CDSS).

Run cleanly from EITHER location:
    1) Project root: uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    2) Inside backend/: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Dict, Optional, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from .inference_service import CDSSInferenceService
from .schemas import (
    BenchmarksResponse,
    HealthResponse,
    ModelsResponse,
    PredictResponse,
    PresetCaseResponse,
)

_service: Optional[CDSSInferenceService] = None


def get_service() -> CDSSInferenceService:
    global _service
    if _service is None:
        _service = CDSSInferenceService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="MammoSense CDSS API",
    version="1.0.0",
    description=(
        "Missing-Modality-Resilient Breast Cancer Decision Support API "
        "powered by calibrated, explainable 7-modality adaptive gated fusion."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health() -> HealthResponse:
    """Return active model identity, device, parameter counts, and checkpoint timestamp."""
    return get_service().get_health()


@app.get("/models", response_model=ModelsResponse, tags=["Registry"])
def list_models() -> ModelsResponse:
    """List verified multimodal, dual-modal, and unimodal checkpoints with disk sizes & metrics."""
    return get_service().get_models()


@app.get("/benchmarks", response_model=BenchmarksResponse, tags=["Benchmarks"])
def get_benchmarks() -> BenchmarksResponse:
    """Serve verified evaluation CSV tables as cleanly typed JSON."""
    return get_service().get_benchmarks()


@app.get("/presets/{preset_id}", response_model=PresetCaseResponse, tags=["Clinical Presets"])
def get_preset(preset_id: str) -> PresetCaseResponse:
    """Load real held-out local test-split modality inputs for one-click CDSS evaluation."""
    try:
        return get_service().get_real_preset(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(
    task_type: str = Form("diagnosis"),
    mammography_file: Optional[UploadFile] = File(None),
    ultrasound_file: Optional[UploadFile] = File(None),
    histopathology_file: Optional[UploadFile] = File(None),
    mri_file: Optional[UploadFile] = File(None),
    clinical_data: Optional[str] = Form(None),
    ehr_data: Optional[str] = Form(None),
    rna_cnv_data: Optional[str] = Form(None),
) -> PredictResponse:
    """Run live missing-modality-resilient inference, calibration, MC Dropout, Grad-CAM, and SHAP."""
    image_bytes: Dict[str, Tuple[str, bytes]] = {}
    for mod_key, up_file in (
        ("mammography", mammography_file),
        ("ultrasound", ultrasound_file),
        ("histopathology", histopathology_file),
        ("mri", mri_file),
    ):
        if up_file is not None and up_file.filename:
            raw = await up_file.read()
            if len(raw) > 0:
                image_bytes[mod_key] = (up_file.filename, raw)

    tabular_texts: Dict[str, Optional[str]] = {
        "clinical": clinical_data.strip() if clinical_data and clinical_data.strip() else None,
        "ehr": ehr_data.strip() if ehr_data and ehr_data.strip() else None,
        "rna_cnv": rna_cnv_data.strip() if rna_cnv_data and rna_cnv_data.strip() else None,
    }

    if not image_bytes and not any(tabular_texts.values()):
        raise HTTPException(
            status_code=400,
            detail="At least one modality image file or tabular payload must be provided.",
        )

    try:
        return await run_in_threadpool(
            get_service().predict,
            image_bytes=image_bytes,
            tabular_texts=tabular_texts,
            task_type=task_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failure: {exc}") from exc
