"""Train TinyVAD on AMI validation split (speaker-disjoint train/dev) and compare vs energy baseline."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diarizer.data import (
    VAL_DEV_INDICES,
    VAL_TRAIN_INDICES,
    load_parquet_meeting,
    merge_speech_intervals,
    segments_to_vad_frames,
)
from src.diarizer.metrics import compute_vad_metrics
from src.diarizer.vad import (
    TinyVAD,
    count_parameters,
    energy_threshold_vad,
    extract_log_mel,
    predict_vad_probs,
)

VAL_PARQUET = ROOT / "data" / "sdm" / "validation" / "0000.parquet"
CKPT_PATH = ROOT / "checkpoints" / "tiny_vad.pt"
LOG_PATH = ROOT / "results" / "vad_training_log.json"

CHUNK_FRAMES = 800   # 8.0 s windows at 100 Hz
STRIDE_FRAMES = 400  # 4.0 s hop


def build_chunks(meetings):
    xs, ys = [], []
    for m in meetings:
        feats = extract_log_mel(m.audio, sr=m.sr)  # (T, 40)
        labels = segments_to_vad_frames(m.segments, m.duration, frame_hop_s=0.01)
        t_len = min(feats.shape[0], len(labels))
        feats = feats[:t_len]
        labels_t = torch.from_numpy(labels[:t_len])
        for start in range(0, t_len - CHUNK_FRAMES + 1, STRIDE_FRAMES):
            end = start + CHUNK_FRAMES
            xs.append(feats[start:end])
            ys.append(labels_t[start:end])
    return torch.stack(xs), torch.stack(ys)


def eval_vad_on_meetings(meetings, probs_list, threshold: float):
    preds, trues = [], []
    for m, probs in zip(meetings, probs_list):
        raw_mask = probs >= threshold
        intervals = merge_speech_intervals(raw_mask, frame_hop_s=0.01, min_speech_s=0.25, min_silence_s=0.20)
        # Reconstruct post-processed frame mask
        t_len = len(probs)
        post_mask = np.zeros(t_len, dtype=bool)
        for s, e in intervals:
            post_mask[max(0, int(round(s * 100))) : min(t_len, int(round(e * 100)))] = True
        true_mask = segments_to_vad_frames(m.segments, m.duration, frame_hop_s=0.01)[:t_len] > 0.5
        preds.append(post_mask)
        trues.append(true_mask)
    return compute_vad_metrics(np.concatenate(preds), np.concatenate(trues))


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading validation meetings...")
    train_meetings = [load_parquet_meeting(VAL_PARQUET, idx) for idx in VAL_TRAIN_INDICES]
    dev_meetings = [load_parquet_meeting(VAL_PARQUET, idx) for idx in VAL_DEV_INDICES]

    # 1. Energy-threshold baseline on dev-val
    baseline_preds, baseline_trues = [], []
    for m in dev_meetings:
        raw = energy_threshold_vad(m.audio, sr=m.sr)
        intervals = merge_speech_intervals(raw, frame_hop_s=0.01, min_speech_s=0.25, min_silence_s=0.20)
        post = np.zeros(len(raw), dtype=bool)
        for s, e in intervals:
            post[max(0, int(round(s * 100))) : min(len(raw), int(round(e * 100)))] = True
        true_mask = segments_to_vad_frames(m.segments, m.duration, frame_hop_s=0.01)[: len(raw)] > 0.5
        baseline_preds.append(post)
        baseline_trues.append(true_mask)
    baseline_metrics = compute_vad_metrics(np.concatenate(baseline_preds), np.concatenate(baseline_trues))
    print(f"Energy Baseline (dev-val): {baseline_metrics}")

    # 2. Build training dataset
    t0 = time.time()
    x_train, y_train = build_chunks(train_meetings)
    pos_ratio = float(y_train.mean().item())
    pos_weight = torch.tensor([(1.0 - pos_ratio) / max(pos_ratio, 1e-4)], dtype=torch.float32)
    print(f"Train chunks: {tuple(x_train.shape)}, speech ratio={pos_ratio:.3f}, pos_weight={pos_weight.item():.3f}")

    loader = DataLoader(TensorDataset(x_train, y_train), batch_size=32, shuffle=True)

    model = TinyVAD(n_mels=40, conv_ch=48, gru_hidden=48)
    n_params = count_parameters(model)
    print(f"TinyVAD trainable parameters: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 10
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_f1 = -1.0
    best_state = None
    best_thresh = 0.5

    for epoch in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        ep_start = time.time()
        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        # Evaluate on dev-val
        dev_probs = [predict_vad_probs(model, m.audio, sr=m.sr) for m in dev_meetings]
        dev_m = eval_vad_on_meetings(dev_meetings, dev_probs, threshold=0.5)
        rec = {
            "epoch": epoch,
            "train_loss": round(ep_loss / max(1, n_batches), 4),
            "dev_f1_at_0.5": dev_m["f1"],
            "dev_recall": dev_m["recall"],
            "dev_precision": dev_m["precision"],
            "dev_fa_rate": dev_m["fa_rate"],
            "epoch_s": round(time.time() - ep_start, 2),
        }
        history.append(rec)
        print(f"Epoch {epoch:02d}/{epochs} | loss={rec['train_loss']:.4f} | dev F1={rec['dev_f1_at_0.5']:.4f} (P={rec['dev_precision']:.4f}, R={rec['dev_recall']:.4f}) | {rec['epoch_s']}s")

        if dev_m["f1"] > best_f1:
            best_f1 = dev_m["f1"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load best weights and tune threshold on dev-val
    model.load_state_dict(best_state)
    dev_probs = [predict_vad_probs(model, m.audio, sr=m.sr) for m in dev_meetings]
    best_dev_metrics = None
    best_thresh_f1 = -1.0
    for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]:
        m_th = eval_vad_on_meetings(dev_meetings, dev_probs, threshold=th)
        if m_th["f1"] > best_thresh_f1:
            best_thresh_f1 = m_th["f1"]
            best_thresh = th
            best_dev_metrics = m_th

    print(f"\nTuned TinyVAD (dev-val, threshold={best_thresh}): {best_dev_metrics}")

    torch.save(
        {
            "state_dict": best_state,
            "n_mels": 40,
            "conv_ch": 48,
            "gru_hidden": 48,
            "threshold": best_thresh,
            "n_params": n_params,
            "version": "tinyvad-v1",
        },
        CKPT_PATH,
    )
    ckpt_kb = CKPT_PATH.stat().st_size / 1024.0
    print(f"Saved checkpoint: {CKPT_PATH} ({ckpt_kb:.1f} KB)")

    log_data = {
        "train_meetings": [m.meeting_id for m in train_meetings],
        "dev_meetings": [m.meeting_id for m in dev_meetings],
        "n_params": n_params,
        "checkpoint_kb": round(ckpt_kb, 1),
        "total_time_s": round(time.time() - t0, 2),
        "energy_baseline_dev": baseline_metrics,
        "tiny_vad_dev_tuned": best_dev_metrics,
        "tuned_threshold": best_thresh,
        "history": history,
    }
    LOG_PATH.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
    print(f"Saved log: {LOG_PATH}")


if __name__ == "__main__":
    main()
