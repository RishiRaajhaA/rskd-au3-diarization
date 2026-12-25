"""Data utilities for loading AMI SDM Parquet splits without speaker leakage."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf


TARGET_SR = 16000

# Validation meetings partitioned with ZERO speaker overlap:
# Train VAD on [0, 1, 3, 5] (all share/connect through FIE038 + team; ~135 min).
# Tune VAD & clustering on [2, 4] (TS3004d, ES2011c; 8 completely unseen speakers; ~73 min).
VAL_TRAIN_INDICES = [0, 1, 3, 5]
VAL_DEV_INDICES = [2, 4]

# Three diverse test meetings with completely disjoint speaker teams & varying overlap:
# [0] EN2002b (26.4% overlap), [1] TS3003a (4.6% overlap), [5] IS1009a (13.6% overlap)
TEST_EVAL_INDICES = [0, 1, 5]


@dataclass
class Segment:
    speaker: str
    start: float
    end: float


@dataclass
class Meeting:
    meeting_id: str
    audio: np.ndarray  # float32 mono 16 kHz
    sr: int
    duration: float
    segments: List[Segment]


def load_parquet_meeting(parquet_path: Path, row_idx: int) -> Meeting:
    """Load a single meeting row from an AMI Parquet file."""
    pf = pq.ParquetFile(parquet_path)
    table = pf.read_row_groups([0]) if pf.num_row_groups == 1 else pf.read()
    audio_dict = table["audio"][row_idx].as_py()
    raw_bytes = audio_dict["bytes"]
    meeting_path = audio_dict.get("path") or f"meeting_{row_idx}"
    meeting_id = meeting_path.replace(".Array1-01.wav", "").replace(".wav", "")

    audio, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1).astype(np.float32)
    if sr != TARGET_SR:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
        sr = TARGET_SR

    starts = table["timestamps_start"][row_idx].as_py()
    ends = table["timestamps_end"][row_idx].as_py()
    speakers = table["speakers"][row_idx].as_py()

    segments = [
        Segment(speaker=str(spk), start=float(s), end=float(e))
        for spk, s, e in zip(speakers, starts, ends)
        if float(e) > float(s)
    ]
    duration = len(audio) / sr
    return Meeting(
        meeting_id=meeting_id,
        audio=audio,
        sr=sr,
        duration=duration,
        segments=segments,
    )


def segments_to_vad_frames(
    segments: List[Segment],
    duration: float,
    frame_hop_s: float = 0.01,
) -> np.ndarray:
    """Convert speaker segments into binary frame-level speech/silence labels."""
    n_frames = int(np.ceil(duration / frame_hop_s))
    labels = np.zeros(n_frames, dtype=np.float32)
    for seg in segments:
        i0 = max(0, int(np.floor(seg.start / frame_hop_s)))
        i1 = min(n_frames, int(np.ceil(seg.end / frame_hop_s)))
        if i1 > i0:
            labels[i0:i1] = 1.0
    return labels


def merge_speech_intervals(
    mask: np.ndarray,
    frame_hop_s: float = 0.01,
    min_speech_s: float = 0.25,
    min_silence_s: float = 0.20,
) -> List[Tuple[float, float]]:
    """Convert binary frame mask into smoothed (start, end) speech intervals."""
    if len(mask) == 0:
        return []

    # Bridge short silences first
    gap_frames = int(round(min_silence_s / frame_hop_s))
    smoothed = mask.astype(bool).copy()
    if gap_frames > 0:
        i = 0
        n = len(smoothed)
        while i < n:
            if not smoothed[i]:
                j = i
                while j < n and not smoothed[j]:
                    j += 1
                if i > 0 and j < n and (j - i) <= gap_frames:
                    smoothed[i:j] = True
                i = j
            else:
                i += 1

    # Extract contiguous regions and filter short bursts
    intervals: List[Tuple[float, float]] = []
    n = len(smoothed)
    i = 0
    while i < n:
        if smoothed[i]:
            j = i
            while j < n and smoothed[j]:
                j += 1
            start_s = i * frame_hop_s
            end_s = j * frame_hop_s
            if (end_s - start_s) >= min_speech_s:
                intervals.append((start_s, end_s))
            i = j
        else:
            i += 1
    return intervals
