"""Window slicing, automatic speaker count clustering, and segment reconstruction."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .data import Segment


def slice_speech_windows(
    speech_intervals: List[Tuple[float, float]],
    window_s: float = 1.5,
    hop_s: float = 0.75,
    min_window_s: float = 0.5,
) -> List[Tuple[float, float]]:
    """Slice continuous speech intervals into overlapping windows for speaker embedding."""
    windows: List[Tuple[float, float]] = []
    for start, end in speech_intervals:
        dur = end - start
        if dur < min_window_s:
            continue
        if dur <= window_s:
            windows.append((start, end))
            continue
        t = start
        while t + window_s <= end + 1e-6:
            windows.append((t, min(end, t + window_s)))
            t += hop_s
        # Cover trailing tail if significant speech remains uncovered
        if windows and (end - windows[-1][1]) >= min_window_s:
            windows.append((max(start, end - window_s), end))
    return windows


def cluster_embeddings(
    embeddings: np.ndarray,
    distance_threshold: float = 0.65,
    max_speakers: int = 12,
) -> np.ndarray:
    """Cluster L2-normalized embeddings without knowing the speaker count beforehand.

    Uses Agglomerative Clustering with average linkage on cosine distance (1 - cos_sim).
    A single threshold handles k=1 naturally (when all distances < threshold) and scales
    to arbitrary numbers of speakers up to max_speakers.
    """
    n = len(embeddings)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1:
        return np.zeros(1, dtype=int)

    # Cosine similarity & distance matrix
    sim = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 2.0)
    np.fill_diagonal(dist, 0.0)

    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    labels = clustering.fit_predict(dist)

    # Guard against over-fragmentation into > max_speakers tiny clusters
    unique, counts = np.unique(labels, return_counts=True)
    if len(unique) > max_speakers:
        clustering = AgglomerativeClustering(
            n_clusters=max_speakers,
            metric="precomputed",
            linkage="average",
        )
        labels = clustering.fit_predict(dist)

    # Relabel clusters cleanly in order of first appearance: 0, 1, 2, ...
    remap = {}
    out = np.zeros_like(labels)
    for i, lbl in enumerate(labels):
        if lbl not in remap:
            remap[lbl] = len(remap)
        out[i] = remap[lbl]
    return out


def windows_to_segments(
    speech_intervals: List[Tuple[float, float]],
    windows: List[Tuple[float, float]],
    labels: np.ndarray,
    duration: float,
    frame_hop_s: float = 0.01,
    min_turn_s: float = 0.25,
) -> List[Segment]:
    """Reconstruct contiguous speaker segments via frame-level voting over speech intervals."""
    if not speech_intervals or len(windows) == 0:
        return []

    n_frames = max(1, int(np.ceil(duration / frame_hop_s)))
    n_clusters = int(labels.max()) + 1

    # Accumulate triangular window weights per cluster at 10ms resolution
    votes = np.zeros((n_clusters, n_frames), dtype=np.float32)
    for (ws, we), lbl in zip(windows, labels):
        i0 = max(0, int(np.floor(ws / frame_hop_s)))
        i1 = min(n_frames, int(np.ceil(we / frame_hop_s)))
        if i1 <= i0:
            continue
        length = i1 - i0
        # Center-weighted triangular window reduces boundary bleed
        tri = 1.0 - np.abs(np.linspace(-1.0, 1.0, length)) * 0.5
        votes[lbl, i0:i1] += tri.astype(np.float32)

    # Active mask only inside detected speech intervals
    speech_mask = np.zeros(n_frames, dtype=bool)
    for s, e in speech_intervals:
        i0 = max(0, int(np.floor(s / frame_hop_s)))
        i1 = min(n_frames, int(np.ceil(e / frame_hop_s)))
        if i1 > i0:
            speech_mask[i0:i1] = True

    frame_spk = np.full(n_frames, -1, dtype=int)
    has_vote = votes.sum(axis=0) > 0
    active_with_vote = speech_mask & has_vote
    frame_spk[active_with_vote] = np.argmax(votes[:, active_with_vote], axis=0)

    # Fill tiny uncovered speech gaps (< min_window_s) inside speech_mask via nearest valid speaker
    uncovered = speech_mask & ~has_vote
    if np.any(uncovered) and np.any(active_with_vote):
        valid_idx = np.where(active_with_vote)[0]
        unc_idx = np.where(uncovered)[0]
        nearest = np.searchsorted(valid_idx, unc_idx)
        nearest = np.clip(nearest, 0, len(valid_idx) - 1)
        frame_spk[unc_idx] = frame_spk[valid_idx[nearest]]

    # Convert frame speaker sequence into contiguous segments
    raw_segs: List[Segment] = []
    i = 0
    while i < n_frames:
        spk = int(frame_spk[i])
        if spk >= 0:
            j = i
            while j < n_frames and frame_spk[j] == spk:
                j += 1
            raw_segs.append(Segment(f"SPEAKER_{spk:02d}", i * frame_hop_s, j * frame_hop_s))
            i = j
        else:
            i += 1

    # Merge tiny speaker flips (< min_turn_s) into neighboring turns if adjacent, or drop
    merged: List[Segment] = []
    for seg in raw_segs:
        if (seg.end - seg.start) < min_turn_s:
            if merged and (seg.start - merged[-1].end) <= 0.05:
                merged[-1] = Segment(merged[-1].speaker, merged[-1].start, seg.end)
            continue
        if merged and merged[-1].speaker == seg.speaker and (seg.start - merged[-1].end) <= 0.25:
            merged[-1] = Segment(merged[-1].speaker, merged[-1].start, seg.end)
        else:
            merged.append(seg)

    # Renumber speakers cleanly in chronological order of appearance
    seen = {}
    final_segs: List[Segment] = []
    for seg in merged:
        if seg.speaker not in seen:
            seen[seg.speaker] = f"SPEAKER_{len(seen):02d}"
        final_segs.append(Segment(seen[seg.speaker], round(seg.start, 3), round(seg.end, 3)))
    return final_segs
