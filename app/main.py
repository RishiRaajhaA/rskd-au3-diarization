"""FastAPI diarization model service with async job queue and CPU inference."""
from __future__ import annotations

import io
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from src.diarizer.embeddings import EcapaEmbedder, MODEL_VERSION as ECAPA_VERSION
from src.diarizer.pipeline import DiarizationPipeline, PipelineConfig
from src.diarizer.vad import load_vad_model

ROOT = Path(__file__).resolve().parent.parent
CKPT_PATH = Path(os.environ.get("VAD_CKPT_PATH", str(ROOT / "checkpoints" / "tiny_vad.pt")))
CFG_PATH = Path(os.environ.get("PIPELINE_CFG_PATH", str(ROOT / "checkpoints" / "pipeline_config.json")))
SAMPLES_DIR = Path(os.environ.get("SAMPLES_DIR", str(ROOT / "samples")))
STATIC_DIR = Path(__file__).resolve().parent / "static"

MAX_DURATION_S = 180.0
MIN_DURATION_S = 0.25
MAX_FILE_BYTES = 80 * 1024 * 1024  # 80 MB
TARGET_SR = 16000

# Thread-safe in-memory job store + single-worker CPU executor to bound RAM (< 8 GB)
jobs_lock = threading.Lock()
jobs: Dict[str, Dict[str, Any]] = {}
executor: Optional[ThreadPoolExecutor] = None

pipeline: Optional[DiarizationPipeline] = None
vad_version: str = "unknown"
startup_error: Optional[str] = None


def get_executor() -> ThreadPoolExecutor:
    global executor
    if executor is None:
        executor = ThreadPoolExecutor(max_workers=1)
    return executor


def get_pipeline() -> DiarizationPipeline:
    global pipeline, vad_version, startup_error
    if pipeline is not None:
        return pipeline
    if not CKPT_PATH.exists():
        raise RuntimeError(f"VAD checkpoint missing at {CKPT_PATH}")
    cfg_dict = json.loads(CFG_PATH.read_text(encoding="utf-8")) if CFG_PATH.exists() else {}
    cfg = PipelineConfig(**cfg_dict)
    vad_model, vad_thresh = load_vad_model(CKPT_PATH, device="cpu")
    if "vad_threshold" not in cfg_dict:
        cfg.vad_threshold = vad_thresh
    vad_version = "tinyvad-v1"
    embedder = EcapaEmbedder(device="cpu")
    pipeline = DiarizationPipeline(vad_model=vad_model, embedder=embedder, config=cfg)
    return pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global startup_error, executor
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        get_pipeline()
    except Exception as exc:  # pragma: no cover
        startup_error = str(exc)
    yield
    if executor is not None:
        executor.shutdown(wait=False)
        executor = None


app = FastAPI(title="AU-3 Speaker Diarization Service", version="1.0.0", lifespan=lifespan)


def decode_audio_bytes(raw_bytes: bytes, filename: str) -> tuple[np.ndarray, int, float]:
    """Decode uploaded audio bytes to mono 16 kHz float32 waveform."""
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(raw_bytes) > MAX_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB upload limit.")

    audio = None
    sr = None
    # Try soundfile first (WAV, FLAC, OGG)
    try:
        data, file_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        audio = data
        sr = int(file_sr)
    except Exception:
        # Fallback to librosa/audioread if available for other formats
        try:
            data, file_sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=False)
            audio = data.T if data.ndim > 1 else data
            sr = int(file_sr)
        except Exception as exc:
            raise ValueError(
                f"Could not decode '{filename or 'file'}' as audio. Please upload a valid WAV, FLAC, or OGG recording."
            ) from exc

    if audio is None or sr is None or audio.size == 0:
        raise ValueError("Decoded audio contains zero samples.")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.asarray(audio, dtype=np.float32)

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains NaN or Inf values.")

    duration = len(audio) / float(sr)
    if duration < MIN_DURATION_S:
        raise ValueError(f"Audio is too short ({duration:.2f}s). Minimum is {MIN_DURATION_S:.2f}s.")
    if duration > MAX_DURATION_S:
        raise ValueError(
            f"Audio duration ({duration:.1f}s) exceeds the 3-minute ({int(MAX_DURATION_S)}s) limit."
        )

    if sr != TARGET_SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
        sr = TARGET_SR

    return audio, sr, duration


def _run_job(job_id: str, audio: np.ndarray, sr: int, duration: float):
    def update_progress(pct: int, stage: str):
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress"] = pct
                jobs[job_id]["stage"] = stage

    try:
        with jobs_lock:
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["progress"] = 5
            jobs[job_id]["stage"] = "Loading models"

        pipe = get_pipeline()
        out = pipe.run(audio, sr=sr, vad_mode="tiny_vad", progress_cb=update_progress)
        segs = [
            {"speaker": s.speaker, "start": round(s.start, 3), "end": round(s.end, 3)}
            for s in out.segments
        ]
        with jobs_lock:
            jobs[job_id].update(
                {
                    "status": "done",
                    "progress": 100,
                    "stage": "Complete",
                    "duration_s": round(duration, 2),
                    "n_speakers": out.n_speakers,
                    "n_windows": out.n_windows,
                    "segments": segs,
                    "error": None,
                }
            )
    except Exception as exc:
        with jobs_lock:
            jobs[job_id].update(
                {
                    "status": "failed",
                    "progress": 100,
                    "stage": "Failed",
                    "error": str(exc),
                }
            )


@app.get("/health")
def health():
    ready = pipeline is not None and startup_error is None
    return {
        "status": "ready" if ready else "starting",
        "ready": ready,
        "models": {
            "vad": vad_version,
            "speaker_embedding": ECAPA_VERSION,
        },
        "device": "cpu",
        "error": startup_error,
    }


@app.post("/diarize")
async def create_diarize_job(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    try:
        audio, sr, duration = decode_audio_bytes(raw_bytes, file.filename or "upload")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "filename": file.filename,
            "status": "queued",
            "progress": 0,
            "stage": "Queued",
            "duration_s": round(duration, 2),
            "n_speakers": 0,
            "n_windows": 0,
            "segments": [],
            "error": None,
        }

    get_executor().submit(_run_job, job_id, audio, sr, duration)
    return {"job_id": job_id, "status": "queued", "duration_s": round(duration, 2)}


@app.get("/diarize/{job_id}")
def get_diarize_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
        return dict(job)


@app.get("/samples")
def list_samples():
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    files = sorted(p.name for p in SAMPLES_DIR.glob("*.wav"))
    return {"samples": files}


@app.get("/samples/{filename}")
def get_sample(filename: str):
    safe_name = Path(filename).name
    target = SAMPLES_DIR / safe_name
    if not target.exists() or target.suffix.lower() != ".wav":
        raise HTTPException(status_code=404, detail="Sample not found.")
    return FileResponse(target, media_type="audio/wav", filename=safe_name)


@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return HTMLResponse(index_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>AU-3 Speaker Diarization</h1>")
