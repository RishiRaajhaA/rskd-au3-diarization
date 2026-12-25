"""API tests for /health, /diarize, /diarize/{job_id}, and bad input handling."""
import io
import time

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app


def _make_wav_bytes(seconds: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, seconds, int(seconds * sr), endpoint=False)
    wav = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


def test_health_endpoint():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert "ready" in body
        assert "models" in body
        assert body["device"] == "cpu"


def test_bad_inputs_rejected_clearly():
    with TestClient(app) as client:
        # Empty file
        r_empty = client.post("/diarize", files={"file": ("empty.wav", b"", "audio/wav")})
        assert r_empty.status_code == 400
        assert "empty" in r_empty.json()["detail"].lower()

        # Non-audio corrupt bytes
        r_bad = client.post("/diarize", files={"file": ("notes.txt", b"not audio bytes", "text/plain")})
        assert r_bad.status_code == 400
        assert "decode" in r_bad.json()["detail"].lower()

        # Too long (> 180s)
        long_wav = _make_wav_bytes(seconds=182.0, sr=8000)
        r_long = client.post("/diarize", files={"file": ("long.wav", long_wav, "audio/wav")})
        assert r_long.status_code == 400
        assert "3-minute" in r_long.json()["detail"].lower()

        # Unknown job ID
        r_missing = client.get("/diarize/doesnotexist")
        assert r_missing.status_code == 404


def test_diarize_roundtrip():
    with TestClient(app) as client:
        wav_bytes = _make_wav_bytes(seconds=2.5, sr=16000)
        res = client.post("/diarize", files={"file": ("tone.wav", wav_bytes, "audio/wav")})
        assert res.status_code == 200
        job_id = res.json()["job_id"]

        for _ in range(40):
            poll = client.get(f"/diarize/{job_id}")
            assert poll.status_code == 200
            data = poll.json()
            if data["status"] in ("done", "failed"):
                assert data["status"] == "done", f"Job failed: {data.get('error')}"
                assert isinstance(data["segments"], list)
                return
            time.sleep(0.25)
        raise AssertionError("Diarization job did not finish in time")
