# AU-3 · Who Spoke When, From One Distant Microphone

End-to-end single-distant-microphone (SDM) speaker diarization system built for the RSKD Labs AU-3 task. It trains a compact PyTorch speech detector (`TinyVAD`), extracts speaker embeddings with pretrained `speechbrain/spkrec-ecapa-voxceleb`, estimates speaker counts automatically without reading labels, diagnoses whether errors stem from speech detection or speaker grouping, and serves the pipeline behind a local API gateway + interactive web timeline on CPU.

---

## Quick Start (One Command)

From a fresh clone:

```bash
docker compose up --build
```

Open **http://localhost:8000** in your browser.
- Upload a WAV/FLAC/OGG recording (up to 3 minutes) or click one of the bundled AMI sample buttons (`samples/*.wav`).
- A progress bar polls `GET /diarize/{job_id}` without freezing the page; finished results render as one coloured row per speaker, and clicking any segment plays that span.

### Local Development Run (Without Docker)

```bash
pip install -r requirements.txt
pip install --no-deps speechbrain
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Example API Calls

```bash
# 1. Check readiness & model versions
curl http://localhost:8000/health

# 2. Submit an audio file (returns job_id immediately)
curl -X POST http://localhost:8000/diarize \
  -F "file=@samples/sample_ami_ts3004d_60s.wav"

# 3. Poll progress and retrieve speaker segments
curl http://localhost:8000/diarize/<job_id>
```

Bad inputs (empty files, corrupt/non-audio files, or recordings > 3 minutes) return HTTP `400` with a clear `detail` message.

---

## Pipeline & Key Design Choices

1. **Data Split & Zero Speaker Leakage (`scripts/inspect_data.py`):**
   - Uses only `sdm/validation/0000.parquet` and `sdm/test/0000.parquet` from `diarizers-community/ami` (`refs/convert/parquet`).
   - Verified `0` shared speaker codes between `validation` (18 speakers) and `test` (16 speakers).
   - Within `validation`, `TinyVAD` was trained on rows `[0, 1, 3, 5]` (`IB4010`, `IB4011`, `IS1008a`, `IB4001`) and all VAD/clustering hyperparameters were tuned strictly on speaker-disjoint rows `[2, 4]` (`TS3004d`, `ES2011c`; 8 unseen speakers).
2. **Trained Speech Detector (`TinyVAD`, `src/diarizer/vad.py`):**
   - **Architecture & size:** 4 residual dilated `Conv1d` blocks (`dilations = 1, 2, 4, 8`, `channels = 48`) over 40-bin per-recording CMVN log-mel frames (25 ms window, 10 ms hop) — **66,241 trainable parameters** (**281.5 KB** checkpoint). Dilated convolutions capture ~1.25 s context while staying 100% parallelizable on CPU (training completed in < 5 min on CPU).
   - **Dev-val comparison vs. energy baseline:**
     - Energy threshold (`-24 dB` vs. 95th-percentile RMS): `F1 = 0.5101` (`P = 0.9815`, `R = 0.3446`, `miss = 65.54%`) — quiet distant speakers fall below a fixed RMS threshold.
     - Tuned `TinyVAD` (`threshold = 0.35`): **`F1 = 0.9165`** (`P = 0.9317`, `R = 0.9018`, `miss = 9.82%`, `fa = 5.36%`).
3. **Speaker Grouping (`src/diarizer/embeddings.py`, `src/diarizer/clustering.py`):**
   - Detected speech intervals are sliced into `1.50 s` windows (`0.75 s` hop), embedded with pretrained `speechbrain/spkrec-ecapa-voxceleb`, **mean-centered per recording** to suppress room/microphone channel bias, L2-normalized, and clustered via Agglomerative Clustering (`average` linkage, cosine distance `threshold = 1.00`, `max_speakers = 12`).
   - Speaker count is **never read from labels**; tuning on `dev-val` automatically recovered `[4, 4]` speakers (`DER = 24.43%`).
   - **One decision & what it cost:** Using recording-mean centering + a fixed `1.00` cosine threshold with `1.50 s` single-label windows makes 90 s CPU inference finish in **5.86 s** (`0.065x` real-time) and cut `dev-val` speaker confusion from `29.08%` to `4.16%`, at the cost of (a) missing simultaneous speakers during overlaps and (b) under-estimating speaker counts (`2–3` instead of `4`) on unseen reverberant test rooms when two voices share similar average distance.

---

## Evaluation & Error Analysis (3 Held-Out Test Meetings)

**Measured on:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`Windows-10-10.0.26300-SP0`, CPU-only).  
**Scoring definition (`src/diarizer/metrics.py`):** `dt = 0.01 s` frame grid, **`collar = 0.25 s`** (±0.25 s around every reference boundary), **overlaps scored** (`skip_overlap = False`), and optimal 1-to-1 Hungarian speaker assignment.

### Results Table (Aggregate across `EN2002b`, `TS3003a`, `IS1009a`)

| RUN | MISSED SPEECH | FALSE ALARM | SPEAKER CONFUSION | TOTAL ERROR RATE |
| --- | --- | --- | --- | --- |
| Your full system | 21.56% | 5.53% | 17.49% | 44.58% |
| Perfect speech boundaries | 11.83% | 0.02% | 23.28% | 35.14% |

### Per-Meeting Error Table

| Meeting | Mode | True/Pred Spks | Missed Speech | False Alarm | Speaker Confusion | Total DER | CPU Time (RTF) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EN2002b | Full system | 4/3 | 27.23% | 2.17% | 11.92% | 41.32% | 129.41s (0.0724x) |
| EN2002b | Perfect boundaries | 4/3 | 19.72% | 0.01% | 15.01% | 34.74% | 148.35s (0.0830x) |
| TS3003a | Full system | 4/3 | 15.61% | 13.37% | 27.95% | 56.93% | 77.71s (0.0516x) |
| TS3003a | Perfect boundaries | 4/3 | 1.52% | 0.06% | 41.67% | 43.25% | 95.14s (0.0632x) |
| IS1009a | Full system | 4/3 | 15.77% | 1.77% | 15.49% | 33.03% | 50.50s (0.0602x) |
| IS1009a | Perfect boundaries | 4/2 | 7.19% | 0.00% | 15.56% | 22.75% | 58.76s (0.0700x) |

### Ground Truth vs. Output Timeline (`IS1009a`, 0–180s)

![Timeline comparison](results/timeline_comparison.png)

### Diagnosis: Which Half to Fix First?

1. **Fix the speaker grouping half first.** Giving the pipeline **perfect speech boundaries** reduces Total DER by only **9.44 percentage points** (`44.58% -> 35.14%`), leaving **79% of the total error intact**. Under oracle VAD, **Speaker Confusion rises to `23.28%`** (reaching `41.67%` on `TS3003a`) because our fixed-threshold agglomerative clustering merges 4 distant-mic speakers into 2–3 clusters (visible around `65–110s` in the `IS1009a` timeline where `FIO087`, `FIO084`, and `FIO089` collapse into `SPEAKER_00`).
2. **What happens when two people talk at once:** Even with perfect VAD, **Missed Speech remains `11.83%`** (`19.72%` on `EN2002b`, which has `26.4%` overlapping speech). Because single-label clustering outputs at most one speaker per frame, every overlap frame guarantees at least one missed speaker.
3. **What still fails:** (a) Single-label assignment cannot represent overlapping speech; (b) fixed cosine threshold `1.00` under-estimates clusters (`2–3` vs `4`) across unseen acoustic rooms; (c) `TinyVAD` produces `13.37%` false alarm on `TS3003a` during long non-speech meeting segments (`65%` speech vs `85%` training speech prior). Next fixes: spectral/VBx clustering with eigengap estimation, overlap-aware segmentation, and noise/silence-augmented VAD training.

---

## Tests & AI Tool Attribution

- **Tests:** Run `pytest -v` (7 passing tests covering DER math/overlap/confusion, interval merging, `/health`, `/diarize` async roundtrip, and HTTP 400/404 bad-input handling).
- **AI & External Code:** Built with Antigravity AI coding assistance for scaffolding the FastAPI service, HTML/JS timeline UI, Dockerfiles, and training/evaluation scripts; all architecture choices, leakage checks, DER scoring logic, validation tuning, and test metrics were executed and verified directly via unit tests and `scripts/evaluate_test.py`. External pretrained model: `speechbrain/spkrec-ecapa-voxceleb` (Apache 2.0); dataset: AMI SDM (`diarizers-community/ami`, CC BY 4.0).
