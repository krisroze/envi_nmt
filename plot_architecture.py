# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.7.0",
#   "numpy>=1.24.0",
# ]
# ///
"""
Generates a clean, publication-ready vector architecture diagram comparing
the two from-scratch NMT architectures (Seq2Seq BiLSTM-Attention vs. Pre-LN Transformer)
for the ACL report (Method section).
"""
from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")


def draw_box(ax, x, y, w, h, text, fc="#e8f1fa", ec="#2b5c8f", fontsize=8.5, bold=False):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.4,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1a1a1a",
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", style="-|>", rad=0.0, ls="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=1.3,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def main():
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Panel A: Seq2Seq BiLSTM + Attention (Left)
    panel_a = FancyBboxPatch(
        (0.15, 0.2), 4.85, 4.95,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fafafa", edgecolor="#999999", linewidth=1.1, linestyle="--",
    )
    ax.add_patch(panel_a)
    ax.text(2.57, 4.95, "(a) Seq2Seq BiLSTM + Attention (From Scratch)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1b365d")

    # Encoder side (Panel A)
    draw_box(ax, 0.4, 0.45, 1.85, 0.55, "Source En Tokens\nEmbedding (d=256)", fc="#eef5fc", ec="#3b73b9")
    draw_box(ax, 0.4, 1.35, 1.85, 0.85, "Packed BiLSTM\nEncoder (3 Layers)\nForward + Backward", fc="#d6e6f7", ec="#2b5c8f", bold=True)
    draw_box(ax, 0.4, 2.55, 1.85, 0.65, "Linear Bridge\n(2d -> d) + tanh\nEncoder Outputs H", fc="#e8f1fa", ec="#2b5c8f")

    draw_arrow(ax, 1.32, 1.0, 1.32, 1.35)
    draw_arrow(ax, 1.32, 2.2, 1.32, 2.55)

    # Decoder side (Panel A)
    draw_box(ax, 2.85, 0.45, 1.9, 0.55, "Target Vi Prefix\nEmbedding (d=256)", fc="#fef4e8", ec="#c87a28")
    draw_box(ax, 2.85, 1.35, 1.9, 0.85, "Unidirectional LSTM\nDecoder (3 Layers)\nHidden State s_t", fc="#fde6cc", ec="#b86b1d", bold=True)
    draw_box(ax, 2.85, 2.55, 1.9, 0.72, "Bahdanau / Luong\nCross-Attention\nContext c_t & Map A", fc="#fff2cc", ec="#b7950b", bold=True)
    draw_box(ax, 2.85, 3.62, 1.9, 0.88, "Concat [s_t; c_t]\n-> Linear + tanh\n-> Softmax (16k)", fc="#e8f8f0", ec="#2e7d52", bold=True)

    draw_arrow(ax, 3.8, 1.0, 3.8, 1.35)
    draw_arrow(ax, 3.8, 2.2, 3.8, 2.55)
    draw_arrow(ax, 3.8, 3.27, 3.8, 3.62)
    # Bridge H -> Attention & Init h,c -> Decoder
    draw_arrow(ax, 2.25, 2.88, 2.85, 2.88, color="#2b5c8f")
    draw_arrow(ax, 2.25, 1.78, 2.85, 1.78, color="#2b5c8f", ls="--")
    ax.text(2.55, 1.95, "init\n(h, c)", ha="center", va="center", fontsize=7.2, color="#2b5c8f")

    # Panel B: Pre-LN Transformer (Right)
    panel_b = FancyBboxPatch(
        (5.3, 0.2), 6.05, 4.95,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#fafafa", edgecolor="#999999", linewidth=1.1, linestyle="--",
    )
    ax.add_patch(panel_b)
    ax.text(8.32, 4.95, "(b) Pre-LN Transformer (From Scratch, No nn.Transformer)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1b365d")

    # Encoder Stack (Panel B)
    draw_box(ax, 5.55, 0.45, 2.45, 0.65, "Source En Embedding * sqrt(d)\n+ Sinusoidal PosEnc", fc="#eef5fc", ec="#3b73b9")
    enc_box = FancyBboxPatch(
        (5.55, 1.4), 2.45, 2.15,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="#e4eef9", edgecolor="#2b5c8f", linewidth=1.4,
    )
    ax.add_patch(enc_box)
    ax.text(6.77, 3.38, "Encoder Layer x L (L=2,3,4)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1b365d")
    draw_box(ax, 5.7, 1.55, 2.15, 0.68, "Pre-LN + Multi-Head\nSelf-Attention (H=8)\n+ Residual (src_mask)", fc="#ffffff", ec="#2b5c8f", fontsize=7.8)
    draw_box(ax, 5.7, 2.45, 2.15, 0.68, "Pre-LN + Position-wise\nFFN (256 -> 1024 -> 256)\n+ Residual", fc="#ffffff", ec="#2b5c8f", fontsize=7.8)
    draw_box(ax, 5.55, 3.85, 2.45, 0.55, "Final LayerNorm\nMemory [B, S, d]", fc="#d6e6f7", ec="#2b5c8f", bold=True)

    draw_arrow(ax, 6.77, 1.1, 6.77, 1.4)
    draw_arrow(ax, 6.77, 2.23, 6.77, 2.45)
    draw_arrow(ax, 6.77, 3.55, 6.77, 3.85)

    # Decoder Stack (Panel B)
    draw_box(ax, 8.55, 0.45, 2.55, 0.65, "Target Vi Embedding * sqrt(d)\n+ Sinusoidal PosEnc", fc="#fef4e8", ec="#c87a28")
    dec_box = FancyBboxPatch(
        (8.55, 1.38), 2.55, 2.52,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="#fdf0e0", edgecolor="#b86b1d", linewidth=1.4,
    )
    ax.add_patch(dec_box)
    ax.text(9.82, 3.74, "Decoder Layer x L (L=2,3,4)", ha="center", va="center", fontsize=8.3, fontweight="bold", color="#7e4810")
    draw_box(ax, 8.7, 1.50, 2.25, 0.60, "Pre-LN + Causal Masked\nSelf-Attention (trg_mask)", fc="#ffffff", ec="#b86b1d", fontsize=7.7)
    draw_box(ax, 8.7, 2.24, 2.25, 0.65, "Pre-LN + Cross-Attention\n(8-Head Map [B, H, T, S])", fc="#fff2cc", ec="#b7950b", fontsize=7.7, bold=True)
    draw_box(ax, 8.7, 3.03, 2.25, 0.55, "Pre-LN + FFN (d_ff=1024)\n+ Residual", fc="#ffffff", ec="#b86b1d", fontsize=7.7)

    draw_box(ax, 8.55, 4.15, 2.55, 0.55, "Final LN -> Linear -> Softmax\n(16k Vocab, Noam + AMP)", fc="#e8f8f0", ec="#2e7d52", bold=True, fontsize=8.0)

    draw_arrow(ax, 9.82, 1.1, 9.82, 1.38)
    draw_arrow(ax, 9.82, 2.10, 9.82, 2.24)
    draw_arrow(ax, 9.82, 2.89, 9.82, 3.03)
    draw_arrow(ax, 9.82, 3.90, 9.82, 4.15)

    # Memory -> Cross-Attention arrow
    draw_arrow(ax, 8.0, 4.12, 8.7, 2.56, color="#2b5c8f", rad=-0.2)
    ax.text(8.26, 3.45, "K, V", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#2b5c8f")

    out_path = Path(__file__).parent / "outputs" / "fig_architecture_overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Diagram] Saved {out_path}")


if __name__ == "__main__":
    main()
