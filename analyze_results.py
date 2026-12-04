import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from configs import NMTConfig


LABEL_MAP = {
    "seq2seq_lstm_bahdanau_bpe": "BiLSTM + Bahdanau (BPE)",
    "seq2seq_lstm_luong_bpe": "BiLSTM + Luong (BPE)",
    "seq2seq_lstm_bahdanau_bpe_tf05": "BiLSTM + Bahdanau (TF=0.5)",
    "transformer_word_20ep": "Transformer (Word, 20ep)",
    "transformer_bpe_20ep": "Transformer (BPE, 20ep)",
    "transformer_sentencepiece_20ep": "Transformer (SentencePiece, 20ep)",
    "transformer_word": "Transformer (Word)",
    "transformer_bpe": "Transformer (BPE)",
    "transformer_sentencepiece": "Transformer (SentencePiece)",
    "transformer_bpe_L2": "Transformer (2 Layers)",
    "transformer_bpe_L4": "Transformer (4 Layers)",
    "transformer_bpe_nopos": "Transformer (No PosEnc)",
    "transformer_bpe_ls0": "Transformer (LS=0.0)",
    "pretrained_envit5_zeroshot": "EnViT5 (Zero-shot)",
    "pretrained_envit5": "EnViT5 (Fine-tuned)",
}


def load_all_metrics(out_dir: Path):
    results = {}
    for p in sorted(out_dir.glob("metrics_*.json")):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            results[data["experiment"]] = data
    return results


def _filter_superseded(results: dict) -> dict:
    """Exclude old 15-epoch duplicate tags when standardized 20-epoch runs exist."""
    superseded = {
        "transformer_word": "transformer_word_20ep",
        "transformer_bpe": "transformer_bpe_20ep",
        "transformer_sentencepiece": "transformer_sentencepiece_20ep",
    }
    return {
        k: v
        for k, v in results.items()
        if not (k in superseded and superseded[k] in results)
    }


def plot_learning_curves(results: dict, out_dir: Path):
    results = _filter_superseded(results)
    exp_keys = [k for k in LABEL_MAP.keys() if k in results] + [
        k for k in results.keys() if k not in LABEL_MAP
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=200)

    for exp_key in exp_keys:
        data = results[exp_key]
        hist = data.get("history", {})
        if not hist.get("val_bleu"):
            continue
        label = LABEL_MAP.get(exp_key, exp_key)
        epochs = range(1, len(hist["train_loss"]) + 1)

        axes[0].plot(epochs, hist["train_loss"], marker="o", markersize=3.5, linewidth=1.8, label=label)
        axes[1].plot(epochs, hist["val_ppl"], marker="s", markersize=3.5, linewidth=1.8, label=label)
        axes[2].plot(epochs, hist["val_bleu"], marker="^", markersize=3.5, linewidth=1.8, label=label)

    axes[0].set_title("Training Cross-Entropy Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].set_title("Validation Perplexity (PPL)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity (Lower is Better)")
    axes[1].set_yscale("log")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].set_title("Validation BLEU Score (Greedy)", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("BLEU Score")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        frameon=True,
        bbox_to_anchor=(0.5, -0.10),
    )
    plt.suptitle("IWSLT'15 English-to-Vietnamese NMT Training Dynamics", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    save_path = out_dir / "fig_learning_curves.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plotter] Saved learning curves to {save_path}")


def plot_bleu_bar_chart(results: dict, out_dir: Path):
    results = _filter_superseded(results)
    exp_keys = [k for k in LABEL_MAP.keys() if k in results] + [
        k for k in results.keys() if k not in LABEL_MAP
    ]
    labels = [LABEL_MAP.get(k, k) for k in exp_keys]
    greedy_scores = [results[k]["test_bleu_greedy"] for k in exp_keys]
    beam_scores = [results[k]["test_bleu_beam"] for k in exp_keys]

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14.0, 5.8), dpi=200)
    rects1 = ax.bar(x - width / 2, greedy_scores, width, label="Greedy Search", color="#5b9bd5")
    rects2 = ax.bar(x + width / 2, beam_scores, width, label="Beam Search (K=4)", color="#ed7d31")

    ax.set_ylabel("Test BLEU Score (tst2013)", fontsize=11, fontweight="bold")
    ax.set_title("Test BLEU Comparison Across Architectures, Tokenizers & Decoders", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=9.5)
    ax.set_ylim(0, max(beam_scores) + 4.5)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(-1, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
            color="#1f4e79",
            fontweight="bold",
        )
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(rect.get_x() + rect.get_width() / 2, h),
            xytext=(1, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
            color="#833c0c",
            fontweight="bold",
        )

    plt.tight_layout()
    save_path = out_dir / "fig_bleu_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Plotter] Saved BLEU bar chart to {save_path}")


def generate_latex_tables(results: dict, out_dir: Path):
    results = _filter_superseded(results)
    exp_keys = [k for k in LABEL_MAP.keys() if k in results] + [
        k for k in results.keys() if k not in LABEL_MAP
    ]
    lines = [
        "% ===================================================================",
        "% LaTeX Quantitative & Qualitative Comparison Tables (UTF-8 / VnTeX)",
        "% ===================================================================",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Quantitative Evaluation on IWSLT'15 English--Vietnamese Test Set (\\texttt{tst2013}).}",
        "\\label{tab:nmt_quantitative}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{Model Architecture} & \\textbf{Tokenizer} & \\textbf{Test Loss} $\\downarrow$ & \\textbf{Test PPL} $\\downarrow$ & \\textbf{BLEU (Greedy)} $\\uparrow$ & \\textbf{BLEU (Beam $K=4$)} $\\uparrow$ \\\\",
        "\\midrule",
    ]

    for k in exp_keys:
        data = results[k]
        name = LABEL_MAP.get(k, k)
        tok = data["tokenizer_type"].capitalize()
        loss_str = f"{data['test_loss']:.4f}" if data["test_loss"] > 0 else "--"
        ppl_str = f"{data['test_ppl']:.2f}" if data["test_ppl"] > 0 else "--"
        g_bleu = f"{data['test_bleu_greedy']:.2f}"
        b_bleu = f"\\textbf{{{data['test_bleu_beam']:.2f}}}"
        lines.append(f"{name} & {tok} & {loss_str} & {ppl_str} & {g_bleu} & {b_bleu} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Qualitative Translation Comparison on Sample Input Sentence.}",
        "\\label{tab:nmt_qualitative}",
        "\\begin{tabular}{lp{10.5cm}}",
        "\\toprule",
        "\\textbf{System} & \\textbf{Sentence / Translation} \\\\",
        "\\midrule",
        "\\textbf{Source (En)} & \\textit{When I was little, I thought my country was the best on the planet.} \\\\",
        "\\textbf{Reference (Vi)} & \\textit{Khi tôi còn nhỏ, tôi nghĩ đất nước mình là tuyệt vời nhất trên hành tinh này.} \\\\",
        "\\midrule",
    ])

    for k in exp_keys:
        data = results[k]
        name = LABEL_MAP.get(k, k)
        pred = data.get("sample_pred_vi", "")
        lines.append(f"{name} & {pred} \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    tex_path = out_dir / "report_tables.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[LaTeX] Saved publication-ready LaTeX tables to {tex_path}")


if __name__ == "__main__":
    cfg = NMTConfig()
    out_dir = cfg.root_dir / "outputs"
    results = load_all_metrics(out_dir)
    if not results:
        print(f"No metrics_*.json files found in {out_dir}!")
    else:
        plot_learning_curves(results, out_dir)
        plot_bleu_bar_chart(results, out_dir)
        generate_latex_tables(results, out_dir)
