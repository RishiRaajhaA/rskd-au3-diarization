"""Tune window length and clustering threshold on AMI validation-dev meetings only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diarizer.clustering import cluster_embeddings, slice_speech_windows, windows_to_segments
from src.diarizer.data import VAL_DEV_INDICES, load_parquet_meeting, merge_speech_intervals
from src.diarizer.embeddings import EcapaEmbedder
from src.diarizer.metrics import aggregate_der, compute_der
from src.diarizer.vad import load_vad_model, predict_vad_probs

VAL_PARQUET = ROOT / "data" / "sdm" / "validation" / "0000.parquet"
VAD_CKPT = ROOT / "checkpoints" / "tiny_vad.pt"
CFG_OUT = ROOT / "checkpoints" / "pipeline_config.json"
LOG_OUT = ROOT / "results" / "tuning_log.json"


def main():
    t0 = time.time()
    vad_model, vad_thresh = load_vad_model(VAD_CKPT, device="cpu")
    embedder = EcapaEmbedder(device="cpu")

    dev_meetings = [load_parquet_meeting(VAL_PARQUET, idx) for idx in VAL_DEV_INDICES]
    # Use first 12 minutes of each dev-val meeting so tuning sweep finishes in ~1-2 min on CPU
    # (still > 24 min of unseen-speaker multi-party speech across 2 distinct meetings)
    max_tune_s = 12 * 60.0
    for m in dev_meetings:
        if m.duration > max_tune_s:
            m.audio = m.audio[: int(max_tune_s * m.sr)]
            m.duration = max_tune_s
            m.segments = [s for s in m.segments if s.start < max_tune_s]
            for s in m.segments:
                if s.end > max_tune_s:
                    s.end = max_tune_s

    print(f"Tuning on dev-val meetings (12-min slices): {[m.meeting_id for m in dev_meetings]} (vad_thresh={vad_thresh})")

    # Run TinyVAD once per dev meeting
    speech_by_meeting = []
    for m in dev_meetings:
        probs = predict_vad_probs(vad_model, m.audio, sr=m.sr)
        intervals = merge_speech_intervals(probs >= vad_thresh, frame_hop_s=0.01, min_speech_s=0.25, min_silence_s=0.20)
        speech_by_meeting.append(intervals)

    window_configs = [
        (1.50, 0.750),
    ]
    dist_thresholds = [0.96, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03]

    trials = []
    best_trial = None

    for win_s, hop_s in window_configs:
        # Extract embeddings once per (win_s, hop_s)
        cached = []
        for m, intervals in zip(dev_meetings, speech_by_meeting):
            t_enc = time.time()
            wins = slice_speech_windows(intervals, window_s=win_s, hop_s=hop_s, min_window_s=0.50)
            embs = embedder.encode_windows(m.audio, wins, sr=m.sr, batch_size=64)
            print(f"  Encoded {m.meeting_id} (win={win_s}s): {len(wins)} windows in {time.time() - t_enc:.1f}s")
            cached.append((m, intervals, wins, embs))

        for d_th in dist_thresholds:
            der_list = []
            est_spks = []
            for m, intervals, wins, embs in cached:
                labels = cluster_embeddings(embs, distance_threshold=d_th, max_speakers=12)
                hyp = windows_to_segments(intervals, wins, labels, duration=m.duration)
                der = compute_der(m.segments, hyp, duration=m.duration, collar_s=0.25)
                der_list.append(der)
                est_spks.append(len({s.speaker for s in hyp}))

            agg = aggregate_der(der_list)
            rec = {
                "window_s": win_s,
                "hop_s": hop_s,
                "distance_threshold": d_th,
                "est_speakers": est_spks,
                **agg.as_pct_dict(),
            }
            trials.append(rec)
            print(
                f"win={win_s:.2f}s hop={hop_s:.3f}s th={d_th:.2f} | "
                f"spks={est_spks} | DER={rec['total_der_pct']:.2f}% "
                f"(miss={rec['missed_speech_pct']:.2f}%, fa={rec['false_alarm_pct']:.2f}%, conf={rec['speaker_confusion_pct']:.2f}%)"
            )
            if best_trial is None or rec["total_der_pct"] < best_trial["total_der_pct"]:
                best_trial = rec

    best_cfg = {
        "vad_threshold": vad_thresh,
        "min_speech_s": 0.25,
        "min_silence_s": 0.20,
        "window_s": best_trial["window_s"],
        "hop_s": best_trial["hop_s"],
        "min_window_s": 0.50,
        "distance_threshold": best_trial["distance_threshold"],
        "max_speakers": 12,
    }
    CFG_OUT.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
    LOG_OUT.write_text(
        json.dumps({"best": best_trial, "elapsed_s": round(time.time() - t0, 2), "trials": trials}, indent=2),
        encoding="utf-8",
    )
    print(f"\nBest config saved to {CFG_OUT}: {best_cfg}")


if __name__ == "__main__":
    main()
