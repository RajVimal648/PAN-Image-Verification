
import os
import uuid
import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Import your core logic
from face_verification import (
    compare_pan_vs_input,
    compare_two_faces,
    MODEL_LISTS,
    THRESHOLD,
)

# ======================
# App Setup
# ======================
app = FastAPI(
    title="PAN Card Face Verification API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ======================
# Pydantic Response Models
# ======================
class VerificationResult(BaseModel):
    matched: bool
    similarity: float
    threshold: float
    pan_face_found: bool
    pan_face_image: Optional[str]   # base64 PNG, omit in summary endpoints
    message: str


class CompareFacesResult(BaseModel):
    matched: bool
    similarity: float
    threshold: float
    message: str


class HealthResponse(BaseModel):
    status: str
    available_models: list[str]
    default_threshold: float


# ======================
# Helpers
# ======================
def save_upload(file: UploadFile) -> Path:
    """Save an uploaded file to a temp location and return its path."""
    ext = Path(file.filename).suffix or ".jpg"
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return dest


def cleanup(path: Path):
    """Delete a temp file (used as a background task)."""
    try:
        path.unlink(missing_ok=True)
    except Exception:
        pass

@app.post(
    "/verify/pan-vs-image",
    response_model=VerificationResult,
    tags=["Verification"]
)
async def verify_pan_vs_image(
    background_tasks: BackgroundTasks,
    pan_card: UploadFile = File(..., description="PAN card image (jpg/png)"),
    image: UploadFile = File(..., description="image (jpg/png)"),
):
    """
    Upload a PAN card image and a selfie.
    Returns whether the two faces match, along with a similarity score.
    """
    pan_path = save_upload(pan_card)
    selfie_path = save_upload(image)

    # Schedule cleanup after response
    background_tasks.add_task(cleanup, pan_path)
    background_tasks.add_task(cleanup, selfie_path)

    try:
        result = compare_pan_vs_input(
            pan_card_path=str(pan_path),
            input_image_path=str(selfie_path),
        )
    except Exception as e:  
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")
    return VerificationResult(**result)

async def verify_two_faces(
    background_tasks: BackgroundTasks,
    image1: UploadFile = File(..., description="First face image"),
    image2: UploadFile = File(..., description="Second face image"),
    arch: str = Form(default="arcface", description=f"Model variant: {MODEL_LISTS}"),
    threshold: float = Form(default=THRESHOLD, description="Cosine similarity threshold"),
):
    """
    Upload two face images and check if they belong to the same person.
    Does NOT extract from a PAN card — compares faces directly.
    """
    if arch not in MODEL_LISTS:
        raise HTTPException(status_code=400, detail=f"Invalid arch. Choose from: {MODEL_LISTS}")

    path1 = save_upload(image1)
    path2 = save_upload(image2)

    background_tasks.add_task(cleanup, path1)
    background_tasks.add_task(cleanup, path2)

    try:
        result = compare_two_faces(
            image_path_1=str(path1),
            image_path_2=str(path2),
            arch=arch,
            threshold=threshold,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

    return CompareFacesResult(**result)


# ======================
# Entry point
# ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)