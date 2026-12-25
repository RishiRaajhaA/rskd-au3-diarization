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
        batch_size: int = 64,
    ) -> np.ndarray:
        """Extract L2-normalized 192-d ECAPA embeddings using length-sorted padded batches."""
        if not windows:
            return np.zeros((0, 192), dtype=np.float32)

        samples = []
        valid_indices = []
        for idx, (s, e) in enumerate(windows):
            i0 = max(0, int(round(s * sr)))
            i1 = min(len(audio), int(round(e * sr)))
            if i1 - i0 >= 400:  # >= 25 ms
                samples.append(audio[i0:i1])
                valid_indices.append(idx)

        embs = np.zeros((len(windows), 192), dtype=np.float32)
        if not samples:
            return embs

        # Sort by length so padded mini-batches minimize wasted compute
        order = sorted(range(len(samples)), key=lambda i: len(samples[i]))
        for b0 in range(0, len(order), batch_size):
            batch_pos = order[b0 : b0 + batch_size]
            lengths = [len(samples[p]) for p in batch_pos]
            max_len = max(lengths)
            batch_arr = np.zeros((len(batch_pos), max_len), dtype=np.float32)
            for r, p in enumerate(batch_pos):
                batch_arr[r, : lengths[r]] = samples[p]

            wav_tensor = torch.from_numpy(batch_arr).to(self.device)
            wav_lens = torch.tensor([l / max_len for l in lengths], dtype=torch.float32, device=self.device)
            vec = self.classifier.encode_batch(wav_tensor, wav_lens=wav_lens)  # (B, 1, 192)
            vec_np = vec.squeeze(1).cpu().numpy().astype(np.float32)
            norms = np.linalg.norm(vec_np, axis=1, keepdims=True)
            vec_np = vec_np / np.maximum(norms, 1e-8)
            for r, p in enumerate(batch_pos):
                embs[valid_indices[p]] = vec_np[r]

        return embs
