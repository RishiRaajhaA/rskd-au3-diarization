"""Evaluate frozen full system vs perfect-speech-boundary (oracle VAD) on 3 test meetings."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diarizer.data import TEST_EVAL_INDICES, VAL_DEV_INDICES, load_parquet_meeting
from src.diarizer.embeddings import EcapaEmbedder
from src.diarizer.metrics import aggregate_der, compute_der
from src.diarizer.pipeline import DiarizationPipeline, PipelineConfig
from src.diarizer.plots import save_timeline_plot
from src.diarizer.vad import load_vad_model

TEST_PARQUET = ROOT / "data" / "sdm" / "test" / "0000.parquet"
VAL_PARQUET = ROOT / "data" / "sdm" / "validation" / "0000.parquet"
VAD_CKPT = ROOT / "checkpoints" / "tiny_vad.pt"
CFG_PATH = ROOT / "checkpoints" / "pipeline_config.json"
OUT_JSON = ROOT / "results" / "test_results.json"
OUT_MD = ROOT / "results" / "error_tables.md"
OUT_PLOT = ROOT / "results" / "timeline_comparison.png"
SAMPLES_DIR = ROOT / "samples"


def eval_mode(pipeline: DiarizationPipeline, meetings, vad_mode: str):
    per_meeting = []
    der_objs = []
    outputs = []
    for m in meetings:
        t0 = time.time()
        out = pipeline.run(
            m.audio,
            sr=m.sr,
            vad_mode=vad_mode,
            oracle_segments=m.segments if vad_mode == "oracle" else None,
        )
        elapsed = time.time() - t0
        der_025 = compute_der(m.segments, out.segments, duration=m.duration, collar_s=0.25)
        der_000 = compute_der(m.segments, out.segments, duration=m.duration, collar_s=0.00)
        true_spks = len({s.speaker for s in m.segments})
        rec = {
            "meeting_id": m.meeting_id,
            "duration_s": round(m.duration, 1),
            "true_speakers": true_spks,
            "pred_speakers": out.n_speakers,
            "n_windows": out.n_windows,
            "cpu_time_s": round(elapsed, 2),
            "rtf": round(elapsed / max(1e-6, m.duration), 4),
            **der_025.as_pct_dict(),
            "total_der_collar0_pct": round(der_000.total_der * 100.0, 2),
        }
        per_meeting.append(rec)
        der_objs.append(der_025)
        outputs.append((out, der_025))
        print(
            f"[{vad_mode}] {m.meeting_id}: spks {out.n_speakers}/{true_spks} | "
            f"miss={rec['missed_speech_pct']}% fa={rec['false_alarm_pct']}% "
            f"conf={rec['speaker_confusion_pct']}% total={rec['total_der_pct']}% "
            f"({rec['cpu_time_s']}s, RTF={rec['rtf']})"
        )
    agg = aggregate_der(der_objs)
    return per_meeting, agg.as_pct_dict(), outputs


def main():
    cfg_dict = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    cfg = PipelineConfig(**cfg_dict)
    vad_model, _ = load_vad_model(VAD_CKPT, device="cpu")
    embedder = EcapaEmbedder(device="cpu")
    pipeline = DiarizationPipeline(vad_model=vad_model, embedder=embedder, config=cfg)

    test_meetings = [load_parquet_meeting(TEST_PARQUET, idx) for idx in TEST_EVAL_INDICES]
    print(f"Evaluating frozen pipeline on 3 test meetings: {[m.meeting_id for m in test_meetings]}")

    full_per, full_agg, full_outs = eval_mode(pipeline, test_meetings, vad_mode="tiny_vad")
    oracle_per, oracle_agg, _ = eval_mode(pipeline, test_meetings, vad_mode="oracle")

    # Save timeline comparison plot on the cleanest/most readable 3-min window (meeting index 2 -> IS1009a, 0..180s)
    m_plot = test_meetings[2]
    out_plot, der_plot = full_outs[2]
    save_timeline_plot(
        reference=m_plot.segments,
        hypothesis=out_plot.segments,
        speaker_mapping=der_plot.speaker_mapping,
        out_path=OUT_PLOT,
        title=f"AMI Test {m_plot.meeting_id} (0–180s) — Full DER: {der_plot.total_der*100:.1f}% (collar=0.25s)",
        window_start_s=0.0,
        window_end_s=180.0,
    )
    print(f"Saved timeline plot: {OUT_PLOT}")

    # Export two <= 90s shareable sample WAVs from validation (CC BY 4.0) for the product demo
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    dev_m = load_parquet_meeting(VAL_PARQUET, VAL_DEV_INDICES[0])
    sf.write(SAMPLES_DIR / "sample_ami_ts3004d_60s.wav", dev_m.audio[: 60 * 16000], 16000)
    dev_m2 = load_parquet_meeting(VAL_PARQUET, VAL_DEV_INDICES[1])
    sf.write(SAMPLES_DIR / "sample_ami_es2011c_90s.wav", dev_m2.audio[60 * 16000 : 150 * 16000], 16000)
    print(f"Saved sample WAVs in {SAMPLES_DIR}")

    machine_info = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "device": "CPU",
    }

    payload = {
        "machine": machine_info,
        "scoring": {
            "grid_dt_s": 0.01,
            "collar_s": 0.25,
            "overlaps_scored": True,
            "speaker_mapping": "Hungarian optimal 1-to-1 assignment",
        },
        "config": cfg_dict,
        "summary": {
            "full_system": full_agg,
            "perfect_speech_boundaries": oracle_agg,
        },
        "per_meeting_full": full_per,
        "per_meeting_oracle": oracle_per,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write formatted Markdown tables
    md_lines = [
        f"Measured on: `{machine_info['processor']}` (`{machine_info['platform']}`, CPU-only)\n",
        "Scoring: `dt = 0.01s`, `collar = 0.25s`, overlaps scored (`skip_overlap = False`), Hungarian 1-to-1 speaker mapping.\n",
        "\n### Results Table (Aggregate across 3 Test Meetings)\n",
        "| RUN | MISSED SPEECH | FALSE ALARM | SPEAKER CONFUSION | TOTAL ERROR RATE |",
        "| --- | --- | --- | --- | --- |",
        f"| Your full system | {full_agg['missed_speech_pct']:.2f}% | {full_agg['false_alarm_pct']:.2f}% | {full_agg['speaker_confusion_pct']:.2f}% | {full_agg['total_der_pct']:.2f}% |",
        f"| Perfect speech boundaries | {oracle_agg['missed_speech_pct']:.2f}% | {oracle_agg['false_alarm_pct']:.2f}% | {oracle_agg['speaker_confusion_pct']:.2f}% | {oracle_agg['total_der_pct']:.2f}% |",
        "\n### Per-Meeting Error Table (Full System vs Perfect Speech Boundaries)\n",
        "| Meeting | Mode | True/Pred Spks | Missed Speech | False Alarm | Speaker Confusion | Total DER | CPU Time (RTF) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r_f, r_o in zip(full_per, oracle_per):
        md_lines.append(
            f"| {r_f['meeting_id']} | Full system | {r_f['true_speakers']}/{r_f['pred_speakers']} | {r_f['missed_speech_pct']:.2f}% | {r_f['false_alarm_pct']:.2f}% | {r_f['speaker_confusion_pct']:.2f}% | {r_f['total_der_pct']:.2f}% | {r_f['cpu_time_s']}s ({r_f['rtf']}x) |"
        )
        md_lines.append(
            f"| {r_o['meeting_id']} | Perfect boundaries | {r_o['true_speakers']}/{r_o['pred_speakers']} | {r_o['missed_speech_pct']:.2f}% | {r_o['false_alarm_pct']:.2f}% | {r_o['speaker_confusion_pct']:.2f}% | {r_o['total_der_pct']:.2f}% | {r_o['cpu_time_s']}s ({r_o['rtf']}x) |"
        )
    OUT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
