"""End-to-end diarization pipeline supporting TinyVAD, EnergyVAD, and Oracle VAD."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from .clustering import cluster_embeddings, slice_speech_windows, windows_to_segments
from .data import Segment, merge_speech_intervals, segments_to_vad_frames
from .embeddings import EcapaEmbedder
from .vad import TinyVAD, energy_threshold_vad, predict_vad_probs


@dataclass
class PipelineConfig:
    vad_threshold: float = 0.50
    min_speech_s: float = 0.25
    min_silence_s: float = 0.20
    window_s: float = 1.50
    hop_s: float = 0.75
    min_window_s: float = 0.50
    distance_threshold: float = 0.65
    max_speakers: int = 12


@dataclass
class DiarizationOutput:
    segments: List[Segment]
    speech_intervals: List[Tuple[float, float]]
    n_windows: int
    n_speakers: int


class DiarizationPipeline:
    """Combines speech detector + pretrained ECAPA embeddings + speaker clustering."""

    def __init__(
        self,
        vad_model: Optional[TinyVAD],
        embedder: EcapaEmbedder,
        config: Optional[PipelineConfig] = None,
    ):
        self.vad_model = vad_model
        self.embedder = embedder
        self.config = config or PipelineConfig()

    def run(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        vad_mode: str = "tiny_vad",
        oracle_segments: Optional[List[Segment]] = None,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> DiarizationOutput:
        duration = len(audio) / sr
        cfg = self.config

        def report(pct: int, msg: str):
            if progress_cb is not None:
                progress_cb(pct, msg)

        report(10, "Detecting speech activity")
        if vad_mode == "oracle":
            if oracle_segments is None:
                raise ValueError("oracle_segments must be provided when vad_mode='oracle'")
            mask = segments_to_vad_frames(oracle_segments, duration, frame_hop_s=0.01) > 0.5
            speech_intervals = merge_speech_intervals(
                mask, frame_hop_s=0.01, min_speech_s=0.05, min_silence_s=0.05
            )
        elif vad_mode == "energy":
            mask = energy_threshold_vad(audio, sr=sr)
            speech_intervals = merge_speech_intervals(
                mask,
                frame_hop_s=0.01,
                min_speech_s=cfg.min_speech_s,
                min_silence_s=cfg.min_silence_s,
            )
        elif vad_mode == "tiny_vad":
            if self.vad_model is None:
                raise ValueError("vad_model is required when vad_mode='tiny_vad'")
            probs = predict_vad_probs(self.vad_model, audio, sr=sr)
            mask = probs >= cfg.vad_threshold
            speech_intervals = merge_speech_intervals(
                mask,
                frame_hop_s=0.01,
                min_speech_s=cfg.min_speech_s,
                min_silence_s=cfg.min_silence_s,
            )
        else:
            raise ValueError(f"Unknown vad_mode: {vad_mode}")

        report(35, "Slicing speech into speaker windows")
        windows = slice_speech_windows(
            speech_intervals,
            window_s=cfg.window_s,
            hop_s=cfg.hop_s,
            min_window_s=cfg.min_window_s,
        )
        if not windows:
            report(100, "No speech detected")
            return DiarizationOutput(segments=[], speech_intervals=speech_intervals, n_windows=0, n_speakers=0)

        report(55, f"Extracting ECAPA speaker embeddings ({len(windows)} windows)")
        embeddings = self.embedder.encode_windows(audio, windows, sr=sr, batch_size=64)

        report(85, "Clustering speakers")
        labels = cluster_embeddings(
            embeddings,
            distance_threshold=cfg.distance_threshold,
            max_speakers=cfg.max_speakers,
        )

        report(95, "Reconstructing speaker timeline")
        segments = windows_to_segments(
            speech_intervals=speech_intervals,
            windows=windows,
            labels=labels,
            duration=duration,
        )
        n_speakers = len({s.speaker for s in segments})
        report(100, "Complete")
        return DiarizationOutput(
            segments=segments,
            speech_intervals=speech_intervals,
            n_windows=len(windows),
            n_speakers=n_speakers,
        )
