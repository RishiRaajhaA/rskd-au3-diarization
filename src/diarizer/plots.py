"""Timeline visualization comparing ground-truth speakers against predicted output."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from .data import Segment


PALETTE = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d"]


def save_timeline_plot(
    reference: List[Segment],
    hypothesis: List[Segment],
    speaker_mapping: Dict[str, str],
    out_path: Path,
    title: str,
    window_start_s: float = 0.0,
    window_end_s: float = 180.0,
) -> None:
    """Render a ground-truth vs hypothesis timeline plot over [window_start_s, window_end_s]."""
    ref_in = [
        Segment(s.speaker, max(window_start_s, s.start), min(window_end_s, s.end))
        for s in reference
        if s.end > window_start_s and s.start < window_end_s
    ]
    hyp_in = [
        Segment(s.speaker, max(window_start_s, s.start), min(window_end_s, s.end))
        for s in hypothesis
        if s.end > window_start_s and s.start < window_end_s
    ]

    ref_spks = sorted({s.speaker for s in ref_in})
    hyp_spks = sorted({s.speaker for s in hyp_in})

    color_by_ref = {spk: PALETTE[i % len(PALETTE)] for i, spk in enumerate(ref_spks)}
    color_by_hyp = {}
    extra_idx = len(ref_spks)
    for spk in hyp_spks:
        mapped = speaker_mapping.get(spk)
        if mapped and mapped in color_by_ref:
            color_by_hyp[spk] = color_by_ref[mapped]
        else:
            color_by_hyp[spk] = PALETTE[extra_idx % len(PALETTE)]
            extra_idx += 1

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1]})

    for row_i, spk in enumerate(ref_spks):
        segs = [(s.start, s.end - s.start) for s in ref_in if s.speaker == spk]
        ax1.broken_barh(segs, (row_i - 0.35, 0.7), facecolors=color_by_ref[spk], alpha=0.88)
    ax1.set_yticks(range(len(ref_spks)))
    ax1.set_yticklabels(ref_spks, fontsize=9)
    ax1.set_title("Ground Truth (Reference Speakers)", fontsize=10, fontweight="bold", loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.set_ylim(-0.6, max(0.6, len(ref_spks) - 0.4))

    for row_i, spk in enumerate(hyp_spks):
        mapped = speaker_mapping.get(spk)
        lbl = f"{spk} (-> {mapped})" if mapped else f"{spk} (unmapped)"
        segs = [(s.start, s.end - s.start) for s in hyp_in if s.speaker == spk]
        ax2.broken_barh(segs, (row_i - 0.35, 0.7), facecolors=color_by_hyp[spk], alpha=0.88)
    ax2.set_yticks(range(len(hyp_spks)))
    ax2.set_yticklabels(
        [f"{spk} (-> {speaker_mapping[spk]})" if spk in speaker_mapping else spk for spk in hyp_spks],
        fontsize=9,
    )
    ax2.set_title("System Prediction (TinyVAD + ECAPA + Clustering)", fontsize=10, fontweight="bold", loc="left")
    ax2.set_xlabel("Time (seconds)", fontsize=10)
    ax2.set_xlim(window_start_s, window_end_s)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.set_ylim(-0.6, max(0.6, len(hyp_spks) - 0.4))

    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
