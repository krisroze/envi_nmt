"""update_readme_table.py

Đọc outputs/metrics_*.json và tự sinh bảng kết quả (có cột số tham số và thời gian train),
sau đó chèn vào README.md giữa 2 marker:

    <!-- RESULTS_TABLE_START -->
    <!-- RESULTS_TABLE_END -->

Nếu README chưa có marker, bảng được in ra màn hình và lưu vào outputs/results_table.md.
Dùng:  python update_readme_table.py [--bold_best]
"""
import argparse
import json
from pathlib import Path

from analyze_results import LABEL_MAP, _filter_superseded, load_all_metrics
from configs import NMTConfig

START = "<!-- RESULTS_TABLE_START -->"
END = "<!-- RESULTS_TABLE_END -->"

TOKENIZER_NAME = {"word": "Word-level", "bpe": "BPE", "sentencepiece": "SentencePiece"}
MODEL_NAME = {
    "seq2seq_lstm": "BiLSTM + {attn}",
    "transformer": "Transformer",
    "pretrained_envit5": "EnViT5",
}


def fmt_params(n):
    if not n:
        return "--"
    return f"{n / 1e6:.1f}M"


def fmt_time(sec):
    if not sec:
        return "--"
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def fmt_pos(x, digits=2):
    # test_ppl = 0.0 ở các file metrics cũ của EnViT5 -> hiển thị "--"
    return f"{x:.{digits}f}" if x and x > 0 else "--"


def sort_key(k):
    order = list(LABEL_MAP.keys())
    return (order.index(k) if k in order else len(order), k)


def build_table(results: dict, bold_best: bool = True) -> str:
    keys = sorted(results.keys(), key=sort_key)
    best_beam = max(results[k]["test_bleu_beam"] for k in keys)

    header = (
        "| Model | Tokenizer | Params | Train time | Test Loss ↓ | Test PPL ↓ "
        "| BLEU (Greedy) ↑ | BLEU (Beam) ↑ |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    )
    rows = []
    for k in keys:
        d = results[k]
        name = LABEL_MAP.get(k, k)
        tok = TOKENIZER_NAME.get(d.get("tokenizer_type", ""), d.get("tokenizer_type", "--"))
        beam = f"{d['test_bleu_beam']:.2f}"
        if bold_best and d["test_bleu_beam"] == best_beam:
            beam = f"**{beam}**"
        rows.append(
            f"| {name} | {tok} | {fmt_params(d.get('num_params'))} "
            f"| {fmt_time(d.get('total_train_time_sec'))} "
            f"| {fmt_pos(d.get('test_loss'), 4)} | {fmt_pos(d.get('test_ppl'))} "
            f"| {d['test_bleu_greedy']:.2f} | {beam} |"
        )
    note = (
        "\n\n_Params = số tham số trainable. Train time = tổng thời gian huấn luyện "
        "(không gồm đánh giá test). `--` = không có dữ liệu (vd. EnViT5 zero-shot không train)._"
    )
    return header + "\n" + "\n".join(rows) + note


def build_ablation_table(results: dict) -> str:
    """Bảng ablation tổng hợp: Attention, TF, LS, PosEnc, Depth, EnViT5."""
    pairs = [
        ("Attention (BiLSTM)", "seq2seq_lstm_bahdanau_bpe", "Bahdanau", "seq2seq_lstm_luong_bpe", "Luong"),
        ("Teacher forcing (BiLSTM)", "seq2seq_lstm_bahdanau_bpe", "1.0", "seq2seq_lstm_bahdanau_bpe_tf05", "0.5"),
        ("Label smoothing (Transformer)", "transformer_bpe_20ep", "0.1", "transformer_bpe_ls0", "0.0"),
        ("Positional Encoding (Transformer)", "transformer_bpe_20ep", "With PosEnc", "transformer_bpe_nopos", "No PosEnc"),
        ("Depth L=3 vs L=2 (Transformer)", "transformer_bpe_20ep", "L=3", "transformer_bpe_L2", "L=2"),
        ("Depth L=3 vs L=4 (Transformer)", "transformer_bpe_20ep", "L=3", "transformer_bpe_L4", "L=4"),
        ("EnViT5 Fine-tuning", "pretrained_envit5_zeroshot", "Zero-shot", "pretrained_envit5", "Fine-tuned"),
    ]
    lines = [
        "| Ablation | Cấu hình A | BLEU (Beam) A | Cấu hình B | BLEU (Beam) B | Δ (B − A) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for title, ka, la, kb, lb in pairs:
        if ka in results and kb in results:
            a, b = results[ka]["test_bleu_beam"], results[kb]["test_bleu_beam"]
            lines.append(f"| {title} | {la} | {a:.2f} | {lb} | {b:.2f} | {b - a:+.2f} |")
    return "\n".join(lines) if len(lines) > 2 else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", type=str, default="README.md")
    ap.add_argument("--no_bold_best", action="store_true")
    args = ap.parse_args()

    cfg = NMTConfig()
    out_dir = cfg.root_dir / "outputs"
    results = _filter_superseded(load_all_metrics(out_dir))
    if not results:
        print(f"Không tìm thấy outputs/metrics_*.json trong {out_dir}")
        return

    block = build_table(results, bold_best=not args.no_bold_best)
    abl = build_ablation_table(results)
    if abl:
        block += "\n\n**Ablation (BLEU beam trên tst2013):**\n\n" + abl

    (out_dir / "results_table.md").write_text(block + "\n", encoding="utf-8")

    readme_path = cfg.root_dir / args.readme
    text = readme_path.read_text(encoding="utf-8")  # universal newline
    with open(readme_path, "r", encoding="utf-8", newline="") as f:
        raw = f.read()
    newline = "\r\n" if "\r\n" in raw else "\n"
    text = raw.replace("\r\n", "\n")
    if START in text and END in text:
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        new_text = (head + START + "\n" + block + "\n" + END + tail).replace("\n", newline)
        readme_path.write_text(new_text, encoding="utf-8", newline="")
        print(f"[README] Đã cập nhật bảng kết quả ({len(results)} thí nghiệm) -> {readme_path}")
    else:
        print(f"[README] Chưa có marker {START} ... {END}; in bảng ra màn hình:\n")
        print(block)


if __name__ == "__main__":
    main()