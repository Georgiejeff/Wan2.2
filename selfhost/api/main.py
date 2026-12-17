from __future__ import annotations

import os
import secrets
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from fastapi import BackgroundTasks, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(os.getenv("WAN_ROOT", "/workspace/Wan2.2")).resolve()
CHECKPOINTS = Path(os.getenv("WAN_CHECKPOINT_DIR", "/workspace/models/Wan2.2-TI2V-5B")).resolve()
OUTPUTS = Path(os.getenv("WAN_OUTPUT_DIR", "/workspace/outputs")).resolve()
UPLOADS = Path(os.getenv("WAN_UPLOAD_DIR", "/workspace/uploads")).resolve()
PYTHON = os.getenv("WAN_PYTHON", "python")
API_KEY = os.getenv("WAN_API_KEY", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "20"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_ORIGINS = [x.strip() for x in os.getenv("CORS_ORIGINS", "*").split(",") if x.strip()]

for directory in (OUTPUTS, UPLOADS):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Wan2.2 Self-hosted Video API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS if ALLOWED_ORIGINS != ["*"] else ["*"],
    allow_credentials=ALLOWED_ORIGINS != ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

jobs: dict[str, dict[str, Any]] = {}
jobs_lock = threading.Lock()
generation_lock = threading.Lock()


class TextRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    size: str = Field(default="1280*704", pattern=r"^(1280\*704|704\*1280)$")
    frame_num: int = Field(default=121, ge=5, le=241)

    @field_validator("frame_num")
    @classmethod
    def validate_frame_num(cls, value: int) -> int:
        if value % 4 != 1:
            raise ValueError("frame_num must be 4n+1 (5–241)")
        return value


def authorize(x_api_key: str | None) -> None:
    if not API_KEY:
        raise HTTPException(status_code=503, detail="WAN_API_KEY is not configured; API access is disabled.")
    if not secrets.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def new_job(prompt: str, mode: str) -> str:
    job_id = uuid.uuid4().hex
    with jobs_lock:
        jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "mode": mode,
            "prompt": prompt,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "progress": "Waiting for the GPU worker",
        }
    return job_id


def run_generation(job_id: str, prompt: str, size: str, frame_num: int, image_path: Path | None = None) -> None:
    output = OUTPUTS / f"{job_id}.mp4"
    command = [
        PYTHON, "generate.py",
        "--task", "ti2v-5B",
        "--size", size,
        "--frame_num", str(frame_num),
        "--ckpt_dir", str(CHECKPOINTS),
        "--offload_model", "True",
        "--t5_cpu",
        "--convert_model_dtype",
        "--prompt", prompt,
        "--save_file", str(output),
    ]
    if image_path:
        command.extend(["--image", str(image_path)])

    try:
        if not (ROOT / "generate.py").is_file():
            raise RuntimeError(f"Wan source not found: {ROOT / 'generate.py'}")
        if not CHECKPOINTS.is_dir():
            raise RuntimeError(f"Checkpoint directory not found: {CHECKPOINTS}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available. Run this service on an NVIDIA GPU worker.")

        # Keep queued jobs queued until they actually acquire the single GPU slot.
        with generation_lock:
            with jobs_lock:
                jobs[job_id].update(status="running", progress="Wan2.2 inference started")
            result = subprocess.run(
                command,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=int(os.getenv("GENERATION_TIMEOUT_SECONDS", "7200")),
            )
        if result.returncode != 0:
            tail = (result.stderr or result.stdout)[-6000:]
            raise RuntimeError(tail or f"generate.py exited with code {result.returncode}")
        if not output.is_file():
            raise RuntimeError("Wan2.2 exited successfully but no MP4 output was found.")
        with jobs_lock:
            jobs[job_id].update(
                status="completed",
                progress="Video generation completed",
                output_url=f"/v1/outputs/{output.name}",
            )
    except Exception as exc:
        with jobs_lock:
            jobs[job_id].update(status="failed", progress="Generation failed", error=str(exc)[-6000:])
    finally:
        if image_path and image_path.exists():
            image_path.unlink(missing_ok=True)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "gpu_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoint_present": CHECKPOINTS.is_dir(),
        "model": "Wan2.2-TI2V-5B",
    }


@app.post("/v1/generations/text")
def generate_text(
    request: TextRequest,
    background_tasks: BackgroundTasks,
    x_api_key: str | None = Header(default=None),
) -> dict[str, str]:
    authorize(x_api_key)
    if not torch.cuda.is_available():
        raise HTTPException(status_code=503, detail="No CUDA GPU is available on this worker.")
    job_id = new_job(request.prompt, "text-to-video")
    background_tasks.add_task(run_generation, job_id, request.prompt, request.size, request.frame_num)
    return {"job_id": job_id, "status": "queued"}


@app.post("/v1/generations/image")
async def generate_image(
    background_tasks: BackgroundTasks,
    prompt: str = Query(min_length=3, max_length=4000),
    image: UploadFile = File(...),
    size: str = Query(default="1280*704", pattern=r"^(1280\*704|704\*1280)$"),
    frame_num: int = Query(default=121, ge=5, le=241),
    x_api_key: str | None = Header(default=None),
) -> dict[str, str]:
    authorize(x_api_key)
    if not torch.cuda.is_available():
        raise HTTPException(status_code=503, detail="No CUDA GPU is available on this worker.")
    if frame_num % 4 != 1:
        raise HTTPException(status_code=422, detail="frame_num must be 4n+1 (5–241).")

    # Read in bounded chunks so an oversized upload cannot consume unbounded RAM.
    chunks: list[bytes] = []
    total_bytes = 0
    while chunk := await image.read(min(1024 * 1024, MAX_UPLOAD_BYTES - total_bytes + 1)):
        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Image must be no larger than {MAX_UPLOAD_MB} MB.")
        chunks.append(chunk)
    if total_bytes == 0:
        raise HTTPException(status_code=413, detail="Image upload must not be empty.")

    payload = b"".join(chunks)
    try:
        with Image.open(BytesIO(payload)) as uploaded_image:
            image_format = (uploaded_image.format or "").upper()
            uploaded_image.verify()
    except Exception as exc:
        raise HTTPException(status_code=415, detail="The uploaded file is not a valid supported image.") from exc

    suffix_by_format = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp", "BMP": ".bmp"}
    suffix = suffix_by_format.get(image_format)
    if suffix is None:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, WEBP, or BMP image.")

    job_id = new_job(prompt, "image-to-video")
    image_path = UPLOADS / f"{job_id}{suffix}"
    image_path.write_bytes(payload)
    background_tasks.add_task(run_generation, job_id, prompt, size, frame_num, image_path)
    return {"job_id": job_id, "status": "queued"}


@app.get("/v1/outputs/{filename}")
def get_output(filename: str, x_api_key: str | None = Header(default=None)) -> FileResponse:
    authorize(x_api_key)
    if Path(filename).name != filename or not filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Invalid output filename.")
    output = OUTPUTS / filename
    if not output.is_file():
        raise HTTPException(status_code=404, detail="Video output not found.")
    return FileResponse(output, media_type="video/mp4", filename=filename)


@app.get("/v1/generations/{job_id}")
def get_generation(job_id: str, x_api_key: str | None = Header(default=None)) -> dict[str, Any]:
    authorize(x_api_key)
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Generation job not found.")
        return dict(job)


# Serve the AITRILL web studio and authenticated user endpoints.
from .webapp import router as aitrill_web_router
app.include_router(aitrill_web_router)
