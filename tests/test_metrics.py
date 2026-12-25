"""Unit tests for DER calculation, VAD helpers, and pipeline invariants."""
import numpy as np

from src.diarizer.data import Segment, merge_speech_intervals
from src.diarizer.metrics import compute_der


def test_der_perfect_match_is_zero():
    ref = [Segment("S1", 0.0, 2.0), Segment("S2", 2.5, 5.0)]
    hyp = [Segment("A", 0.0, 2.0), Segment("B", 2.5, 5.0)]
    res = compute_der(ref, hyp, duration=5.5, collar_s=0.0)
    assert res.total_der == 0.0
    assert res.speaker_mapping == {"A": "S1", "B": "S2"}


def test_der_overlap_causes_missed_speech_for_single_label():
    ref = [Segment("S1", 0.0, 4.0), Segment("S2", 2.0, 4.0)]  # 4s + 2s = 6s ref speaker-time
    hyp = [Segment("A", 0.0, 4.0)]  # predicts 1 speaker throughout
    res = compute_der(ref, hyp, duration=4.0, collar_s=0.0)
    assert abs(res.missed_speech - (2.0 / 6.0)) < 1e-3
    assert res.false_alarm == 0.0
    assert res.speaker_confusion == 0.0


def test_der_speaker_confusion_split():
    ref = [Segment("S1", 0.0, 2.0), Segment("S2", 2.0, 4.0)]
    hyp = [Segment("A", 0.0, 4.0)]  # merges both into A -> 2s correct, 2s confusion
    res = compute_der(ref, hyp, duration=4.0, collar_s=0.0)
    assert res.missed_speech == 0.0
    assert res.false_alarm == 0.0
    assert abs(res.speaker_confusion - 0.5) < 1e-3


def test_merge_speech_intervals_bridges_short_gaps():
    mask = np.zeros(100, dtype=bool)
    mask[10:40] = True
    mask[45:80] = True  # 50 ms gap (< 200 ms)
    intervals = merge_speech_intervals(mask, frame_hop_s=0.01, min_speech_s=0.2, min_silence_s=0.2)
    assert len(intervals) == 1
    assert abs(intervals[0][0] - 0.10) < 1e-6
    assert abs(intervals[0][1] - 0.80) < 1e-6
