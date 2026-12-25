"""Pretrained speaker embedding extractor wrapping speechbrain/spkrec-ecapa-voxceleb."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio

# Compatibility shim for torchaudio >= 2.9 where list_audio_backends was removed
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

from speechbrain.inference.speaker import EncoderClassifier


DEFAULT_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_VERSION = "speechbrain/spkrec-ecapa-voxceleb"


class EcapaEmbedder:
    """CPU-friendly batched wrapper around SpeechBrain ECAPA-TDNN."""

    def __init__(
        self,
        source: str = DEFAULT_MODEL_SOURCE,
        savedir: Optional[Path] = None,
        device: str = "cpu",
    ):
        if savedir is None:
            savedir = Path(os.environ.get("ECAPA_SAVEDIR", "pretrained_models/ecapa"))
        savedir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.classifier = EncoderClassifier.from_hparams(
            source=source,
            savedir=str(savedir),
            run_opts={"device": device},
        )
        self.classifier.eval()

    @torch.no_grad()
    def encode_windows(
        self,
        audio: np.ndarray,
        windows: list[tuple[float, float]],
        sr: int = 16000,
        batch_size: int = 32,
    ) -> np.ndarray:
        """Extract L2-normalized 192-d ECAPA embeddings for a list of (start_s, end_s) windows."""
        if not windows:
            return np.zeros((0, 192), dtype=np.float32)

        # Group by exact sample length so equal-length windows batch without padding distortion
        samples = [
            audio[max(0, int(round(s * sr))) : min(len(audio), int(round(e * sr)))]
            for s, e in windows
        ]
        max_len = max(len(x) for x in samples)
        embs = np.zeros((len(samples), 192), dtype=np.float32)

        # Bucket by length for clean batching (most windows share identical window_s length)
        by_len: dict[int, list[int]] = {}
        for idx, wav in enumerate(samples):
            by_len.setdefault(len(wav), []).append(idx)

        for length, idxs in by_len.items():
            if length < 400:  # < 25 ms cannot form STFT window
                continue
            for b0 in range(0, len(idxs), batch_size):
                batch_idxs = idxs[b0 : b0 + batch_size]
                batch_arr = np.stack([samples[i] for i in batch_idxs], axis=0)
                wav_tensor = torch.from_numpy(batch_arr.astype(np.float32)).to(self.device)
                vec = self.classifier.encode_batch(wav_tensor)  # (B, 1, 192)
                vec_np = vec.squeeze(1).cpu().numpy().astype(np.float32)
                # L2 normalize
                norms = np.linalg.norm(vec_np, axis=1, keepdims=True)
                vec_np = vec_np / np.maximum(norms, 1e-8)
                for local_i, orig_i in enumerate(batch_idxs):
                    embs[orig_i] = vec_np[local_i]

        return embs
