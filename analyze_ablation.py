# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "sacrebleu>=2.4.0",
#   "matplotlib>=3.7.0",
#   "numpy>=1.24.0",
# ]
# ///
"""
Quantitative Ablation & Error Analysis Script (TV3 — Transformer Ablations).
Analyzes saved `outputs/preds_*.json` files to compute:
  1. Overall corpus BLEU and chrF++ (Beam & Greedy)
  2. BLEU breakdown across 4 source sentence length buckets (<15, 15-25, 26-40, >40 words)
  3. Repetition & length-ratio diagnostics (highlighting No-PosEnc collapse)
  4. Publication-ready figure: outputs/fig_ablation_length_bleu.png
  5. Qualitative comparison examples where L4/L2 succeed and No-PosEnc collapses
"""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sacrebleu

matplotlib.use("Agg")

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"

BUCKETS: List[Tuple[str, int, int]] = [
    ("<15", 0, 14),
    ("15-25", 15, 25),
    ("26-40", 26, 40),
    (">40", 41, 999),
]

DISPLAY_NAMES = {
    "transformer_bpe_nopos": "Transformer (No PosEnc, L=3)",
    "transformer_bpe_L2": "Transformer (L=2)",
    "transformer_bpe_L4": "Transformer (L=4)",
    "transformer_bpe": "Transformer (L=3, BPE)",
    "seq2seq_lstm_bahdanau_bpe": "BiLSTM + Bahdanau (BPE)",
    "seq2seq_lstm_luong_bpe": "BiLSTM + Luong (BPE)",
    "pretrained_envit5": "EnViT5 (Fine-Tuned)",
}


def repetition_rate(sentences: List[str]) -> float:
    """Fraction of adjacent bigrams that repeat consecutively (e.g., 'cô bé cô bé')."""
    total_bigrams = 0
    repeated = 0
    for s in sentences:
        toks = s.split()
        for i in range(len(toks) - 3):
            total_bigrams += 1
            if toks[i : i + 2] == toks[i + 2 : i + 4]:
                repeated += 1
    return (repeated / max(1, total_bigrams)) * 100.0


def analyze_all():
    pred_files = sorted(OUT_DIR.glob("preds_*.json"))
    if not pred_files:
        print(f"No preds_*.json files found in {OUT_DIR}")
        return

    summary: Dict[str, dict] = {}
    loaded: Dict[str, dict] = {}

    for p in pred_files:
        data = json.loads(p.read_text(encoding="utf-8"))
        exp = data["experiment"]
        loaded[exp] = data

        src = data["src"]
        ref = data["ref"]
        greedy = data["greedy_pred"]
        beam = data["beam_pred"]

        bleu_g = sacrebleu.corpus_bleu(greedy, [ref], force=True).score
        bleu_b = sacrebleu.corpus_bleu(beam, [ref], force=True).score
        chrf_b = sacrebleu.corpus_chrf(beam, [ref], word_order=2).score
        rep_b = repetition_rate(beam)

        bucket_scores = {}
        for bname, lo, hi in BUCKETS:
            idx = [i for i, s in enumerate(src) if lo <= len(s.split()) <= hi]
            if idx:
                b_bleu = sacrebleu.corpus_bleu(
                    [beam[i] for i in idx], [[ref[i] for i in idx]], force=True
                ).score
                bucket_scores[bname] = {"n": len(idx), "bleu": round(b_bleu, 2)}

        summary[exp] = {
            "label": DISPLAY_NAMES.get(exp, exp),
            "n_test": len(src),
            "bleu_greedy": round(bleu_g, 2),
            "bleu_beam": round(bleu_b, 2),
            "chrf2_beam": round(chrf_b, 2),
            "bigram_rep_pct": round(rep_b, 3),
            "buckets": bucket_scores,
        }

    # Print clean summary table
    print("=" * 88)
    print(f"{'Experiment':<30} | {'BLEU(G)':>7} | {'BLEU(B)':>7} | {'chrF++':>6} | {'Rep%':>5} | Buckets (<15 / 15-25 / 26-40 / >40)")
    print("-" * 88)
    for exp, st in summary.items():
        b_str = " / ".join(f"{st['buckets'][b[0]]['bleu']:.2f}" for b in BUCKETS if b[0] in st["buckets"])
        print(
            f"{st['label']:<30} | {st['bleu_greedy']:>7.2f} | {st['bleu_beam']:>7.2f} | "
            f"{st['chrf2_beam']:>6.2f} | {st['bigram_rep_pct']:>5.2f} | {b_str}"
        )
    print("=" * 88)

    # Plot BLEU vs Sentence Length
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    x = np.arange(len(BUCKETS))
    x_labels = [f"{b[0]} words\n(N={next(iter(summary.values()))['buckets'][b[0]]['n']})" for b in BUCKETS]

    markers = ["o", "s", "^", "D", "v"]
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd"]
    for idx_m, (exp, st) in enumerate(summary.items()):
        ys = [st["buckets"][b[0]]["bleu"] for b in BUCKETS]
        col = colors[idx_m % len(colors)]
        ax.plot(
            x,
            ys,
            marker=markers[idx_m % len(markers)],
            linewidth=2.3,
            markersize=7,
            color=col,
            label=st["label"],
        )
        y_off = -14 if exp == "transformer_bpe_L2" else 8
        for xi, yi in zip(x, ys):
            ax.annotate(
                f"{yi:.1f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, y_off),
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color=col,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("Test BLEU (Beam K=4)", fontsize=11, fontweight="bold")
    ax.set_title("Transformer Ablation: Test BLEU by Source Sentence Length (tst2013)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=9.5, loc="best")
    ax.set_ylim(0, max(35, max(v["bleu_beam"] for v in summary.values()) + 6))
    plt.tight_layout()
    fig_path = OUT_DIR / "fig_ablation_length_bleu.png"
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plotter] Saved {fig_path}")

    # Find top qualitative examples where L4 strongly outperforms nopos
    if "transformer_bpe_L4" in loaded and "transformer_bpe_nopos" in loaded:
        src = loaded["transformer_bpe_L4"]["src"]
        ref = loaded["transformer_bpe_L4"]["ref"]
        h_l4 = loaded["transformer_bpe_L4"]["beam_pred"]
        h_l2 = loaded["transformer_bpe_L2"]["beam_pred"] if "transformer_bpe_L2" in loaded else [""] * len(src)
        h_np = loaded["transformer_bpe_nopos"]["beam_pred"]

        scored = []
        for i in range(len(src)):
            wlen = len(src[i].split())
            if 12 <= wlen <= 28:
                s_l4 = sacrebleu.sentence_bleu(h_l4[i], [ref[i]]).score
                s_np = sacrebleu.sentence_bleu(h_np[i], [ref[i]]).score
                scored.append((s_l4 - s_np, i, s_l4, s_np))
        scored.sort(reverse=True)
        print("\nTop 3 Qualitative Contrast Examples (L4 vs No-PosEnc):")
        examples = []
        for diff, i, s_l4, s_np in scored[:3]:
            ex = {
                "idx": i,
                "src": src[i],
                "ref": ref[i],
                "L4": h_l4[i],
                "L2": h_l2[i],
                "nopos": h_np[i],
                "bleu_L4": round(s_l4, 1),
                "bleu_nopos": round(s_np, 1),
            }
            examples.append(ex)
            print(f"\n--- Example #{i} (L4 sBLEU={s_l4:.1f} vs NoPos={s_np:.1f}) ---")
            print(f"  SRC  : {src[i]}")
            print(f"  REF  : {ref[i]}")
            print(f"  L4   : {h_l4[i]}")
            print(f"  L2   : {h_l2[i]}")
            print(f"  NoPos: {h_np[i]}")
        summary["qualitative_examples"] = examples

    out_json = OUT_DIR / "ablation_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Done] Saved analysis summary to {out_json}")


if __name__ == "__main__":
    analyze_all()
