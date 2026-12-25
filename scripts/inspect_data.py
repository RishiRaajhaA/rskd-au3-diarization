"""Inspect AMI SDM validation and test Parquet files and check speaker overlap across splits."""
import io
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sdm"


def inspect_split(name: str):
    path = DATA_DIR / name / "0000.parquet"
    pf = pq.ParquetFile(path)
    print(f"\n=== {name.upper()} ({path}) ===")
    print("Schema:", pf.schema_arrow)
    table = pf.read()
    print("Num rows (meetings):", table.num_rows)

    cols = table.column_names
    speakers_all = set()
    rows_summary = []

    for i in range(table.num_rows):
        row = {c: table[c][i].as_py() for c in cols}
        audio_info = row.get("audio", {})
        # Decode header only to get duration & sample rate without holding huge arrays long
        raw_bytes = audio_info.get("bytes")
        sr, duration_s = None, None
        if raw_bytes:
            with sf.SoundFile(io.BytesIO(raw_bytes)) as f:
                sr = f.samplerate
                duration_s = len(f) / f.samplerate
        starts = row["timestamps_start"]
        ends = row["timestamps_end"]
        spks = row["speakers"]
        uniq_spks = sorted(set(spks))
        speakers_all.update(uniq_spks)

        # Compute total speech & overlap duration on 10ms grid
        n_frames = int(round(duration_s * 100)) if duration_s else 0
        counts = [0] * n_frames
        for s, e in zip(starts, ends):
            i0 = max(0, int(round(s * 100)))
            i1 = min(n_frames, int(round(e * 100)))
            for k in range(i0, i1):
                counts[k] += 1
        speech_frames = sum(1 for c in counts if c > 0)
        overlap_frames = sum(1 for c in counts if c > 1)
        speech_pct = 100.0 * speech_frames / max(1, n_frames)
        overlap_pct_of_speech = 100.0 * overlap_frames / max(1, speech_frames)

        summary = {
            "idx": i,
            "path": audio_info.get("path"),
            "sr": sr,
            "dur_min": round(duration_s / 60.0, 2) if duration_s else None,
            "n_segs": len(starts),
            "speakers": uniq_spks,
            "speech_pct": round(speech_pct, 1),
            "overlap_pct_speech": round(overlap_pct_of_speech, 1),
        }
        rows_summary.append(summary)
        print(f"  [{i}] {summary}")

    return speakers_all, rows_summary


if __name__ == "__main__":
    val_spks, _ = inspect_split("validation")
    test_spks, _ = inspect_split("test")
    overlap = sorted(val_spks & test_spks)
    print("\n=== SPEAKER LEAKAGE CHECK ===")
    print(f"Validation speakers ({len(val_spks)}): {sorted(val_spks)}")
    print(f"Test speakers ({len(test_spks)}): {sorted(test_spks)}")
    print(f"Overlap between validation and test: {overlap}")
