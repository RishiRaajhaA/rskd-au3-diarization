"""Reproducible Diarization Error Rate (DER) & VAD metric computation.

Scoring choices (explicitly documented for reproducibility):
- Discrete evaluation grid: dt = 0.01 s (10 ms frames).
- Collar (boundary tolerance): default 0.25 s half-collar around each reference
  segment start and end (+/- 0.25 s, standard NIST/pyannote tolerance).
- Overlapping speech: SCORED (skip_overlap=False). Every active reference speaker
  at frame t counts toward reference speech time. Because single-label clustering
  assigns at most 1 speaker per frame, overlap frames necessarily incur
  Missed Speech for the unrepresented simultaneous speaker(s).
- Optimal 1-to-1 speaker mapping: Hungarian algorithm (linear_sum_assignment)
  maximizing matched frame count between reference speakers and predicted labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .data import Segment


@dataclass
class DERResult:
    missed_speech: float      # fraction [0, 1+]
    false_alarm: float        # fraction [0, 1+]
    speaker_confusion: float  # fraction [0, 1+]
    total_der: float          # missed + false_alarm + speaker_confusion
    ref_speech_s: float
    collar_s: float
    speaker_mapping: Dict[str, str]  # hyp_speaker -> ref_speaker

    def as_pct_dict(self) -> Dict[str, float]:
        return {
            "missed_speech_pct": round(self.missed_speech * 100.0, 2),
            "false_alarm_pct": round(self.false_alarm * 100.0, 2),
            "speaker_confusion_pct": round(self.speaker_confusion * 100.0, 2),
            "total_der_pct": round(self.total_der * 100.0, 2),
            "ref_speech_s": round(self.ref_speech_s, 2),
        }


def compute_der(
    reference: List[Segment],
    hypothesis: List[Segment],
    duration: float,
    collar_s: float = 0.25,
    dt: float = 0.01,
) -> DERResult:
    """Compute Missed Speech, False Alarm, Speaker Confusion, and Total DER."""
    n_frames = max(1, int(np.ceil(duration / dt)))

    ref_speakers = sorted({s.speaker for s in reference})
    hyp_speakers = sorted({s.speaker for s in hypothesis})
    ref_idx = {s: i for i, s in enumerate(ref_speakers)}
    hyp_idx = {s: i for i, s in enumerate(hyp_speakers)}

    ref_mat = np.zeros((len(ref_speakers), n_frames), dtype=bool)
    hyp_mat = np.zeros((len(hyp_speakers), n_frames), dtype=bool)

    collar_frames = int(round(collar_s / dt))
    eval_mask = np.ones(n_frames, dtype=bool)

    for seg in reference:
        i0 = max(0, int(np.floor(seg.start / dt)))
        i1 = min(n_frames, int(np.ceil(seg.end / dt)))
        if i1 > i0:
            ref_mat[ref_idx[seg.speaker], i0:i1] = True
            if collar_frames > 0:
                eval_mask[max(0, i0 - collar_frames) : min(n_frames, i0 + collar_frames)] = False
                eval_mask[max(0, i1 - collar_frames) : min(n_frames, i1 + collar_frames)] = False

    for seg in hypothesis:
        i0 = max(0, int(np.floor(seg.start / dt)))
        i1 = min(n_frames, int(np.ceil(seg.end / dt)))
        if i1 > i0:
            hyp_mat[hyp_idx[seg.speaker], i0:i1] = True

    ref_eval = ref_mat[:, eval_mask] if len(ref_speakers) else np.zeros((0, int(eval_mask.sum())), dtype=bool)
    hyp_eval = hyp_mat[:, eval_mask] if len(hyp_speakers) else np.zeros((0, int(eval_mask.sum())), dtype=bool)

    n_ref = ref_eval.sum(axis=0).astype(np.float64)
    n_hyp = hyp_eval.sum(axis=0).astype(np.float64)
    total_ref_frames = float(n_ref.sum())

    if total_ref_frames == 0.0:
        return DERResult(0.0, 0.0, 0.0, 0.0, 0.0, collar_s, {})

    # Optimal 1-to-1 speaker mapping via Hungarian algorithm
    mapping: Dict[str, str] = {}
    correct_frames = 0.0
    if len(ref_speakers) > 0 and len(hyp_speakers) > 0:
        # co_occ[r, h] = frames where ref speaker r and hyp speaker h are both active
        co_occ = ref_eval.astype(np.int64) @ hyp_eval.T.astype(np.int64)
        r_ind, c_ind = linear_sum_assignment(-co_occ)
        for r, c in zip(r_ind, c_ind):
            if co_occ[r, c] > 0:
                mapping[hyp_speakers[c]] = ref_speakers[r]
                correct_frames += float(co_occ[r, c])

    missed_frames = float(np.maximum(0.0, n_ref - n_hyp).sum())
    fa_frames = float(np.maximum(0.0, n_hyp - n_ref).sum())
    # Frames where both ref and hyp have active speaker(s), minus correctly mapped speakers
    confusion_frames = float(np.minimum(n_ref, n_hyp).sum()) - correct_frames

    missed = missed_frames / total_ref_frames
    fa = fa_frames / total_ref_frames
    confusion = confusion_frames / total_ref_frames
    total = missed + fa + confusion

    return DERResult(
        missed_speech=missed,
        false_alarm=fa,
        speaker_confusion=confusion,
        total_der=total,
        ref_speech_s=total_ref_frames * dt,
        collar_s=collar_s,
        speaker_mapping=mapping,
    )


def compute_vad_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> Dict[str, float]:
    """Compute frame-level VAD Precision, Recall, F1, Accuracy, Missed, False Alarm."""
    n = min(len(pred_mask), len(true_mask))
    p = pred_mask[:n].astype(bool)
    t = true_mask[:n].astype(bool)

    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    tn = int(np.sum(~p & ~t))

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)
    acc = (tp + tn) / max(1, n)
    miss_rate = fn / max(1, tp + fn)
    fa_rate = fp / max(1, tp + tn)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "miss_rate": round(miss_rate, 4),
        "fa_rate": round(fa_rate, 4),
    }


def aggregate_der(results: List[DERResult]) -> DERResult:
    """Duration-weighted aggregate DER across multiple meetings."""
    total_ref = sum(r.ref_speech_s for r in results)
    if total_ref == 0:
        return DERResult(0.0, 0.0, 0.0, 0.0, 0.0, results[0].collar_s if results else 0.25, {})
    missed = sum(r.missed_speech * r.ref_speech_s for r in results) / total_ref
    fa = sum(r.false_alarm * r.ref_speech_s for r in results) / total_ref
    conf = sum(r.speaker_confusion * r.ref_speech_s for r in results) / total_ref
    return DERResult(
        missed_speech=missed,
        false_alarm=fa,
        speaker_confusion=conf,
        total_der=missed + fa + conf,
        ref_speech_s=total_ref,
        collar_s=results[0].collar_s,
        speaker_mapping={},
    )
