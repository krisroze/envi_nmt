# app.py
"""
Interactive Gradio Demo for Đề tài 8: English-to-Vietnamese Neural Machine Translation.
Features:
  - Auto-discovers trained checkpoints in checkpoints/*_best.pt
  - Supports Greedy Search and Beam Search (K=1..8, length penalty alpha)
  - Displays Vietnamese translation, inference latency (ms), live 2D Cross-Attention
    heatmap, and 8-Head Transformer Cross-Attention grid.

Usage:
    python app.py              # Local launch (http://127.0.0.1:7860)
    python app.py --share      # Public Gradio link (ideal for Kaggle/Colab presentation)
"""
import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from configs import NMTConfig
from dataset import UnifiedTokenizer
from decoding import beam_search_decode, greedy_decode_sentence
from models.seq2seq_lstm import Seq2SeqLSTM
from models.transformer import Transformer

matplotlib.use("Agg")

MODEL_CACHE: Dict[str, Tuple[torch.nn.Module, NMTConfig, UnifiedTokenizer, UnifiedTokenizer]] = {}

EXAMPLE_SENTENCES = [
    ["When I was little, I thought my country was the best on the planet."],
    ["The young Vietnamese scientist published an important research paper."],
    ["The book that my teacher recommended yesterday was very inspiring."],
    ["Although the weather was terrible and the road was crowded, we arrived on time."],
]


def discover_checkpoints(ckpt_dir: Path) -> List[str]:
    if not ckpt_dir.exists():
        return []
    files = sorted(ckpt_dir.glob("*_best.pt"))
    if not files:
        files = sorted(ckpt_dir.glob("*.pt"))
    return [str(p) for p in files]


def get_or_load_model(ckpt_path_str: str):
    if ckpt_path_str in MODEL_CACHE:
        return MODEL_CACHE[ckpt_path_str]

    ckpt_path = Path(ckpt_path_str)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg: NMTConfig = ckpt["config"]
    cfg.device = device

    src_tok = UnifiedTokenizer(cfg, lang="en")
    src_tok.train_or_load(cfg.processed_data_dir / "train.clean.en", cfg.src_vocab_size)

    trg_tok = UnifiedTokenizer(cfg, lang="vi")
    trg_tok.train_or_load(cfg.processed_data_dir / "train.clean.vi", cfg.trg_vocab_size)

    if cfg.model_type.lower() == "seq2seq_lstm":
        model = Seq2SeqLSTM(src_tok.vocab_size, trg_tok.vocab_size, cfg)
    elif cfg.model_type.lower() == "transformer":
        model = Transformer(src_tok.vocab_size, trg_tok.vocab_size, cfg)
    else:
        raise ValueError(f"Unsupported model_type: {cfg.model_type}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    MODEL_CACHE[ckpt_path_str] = (model, cfg, src_tok, trg_tok)
    return MODEL_CACHE[ckpt_path_str]


def build_heatmap_figure(
    src_tokens: List[str],
    trg_tokens: List[str],
    attn_matrix: torch.Tensor,
    title: str,
) -> plt.Figure:
    attn = attn_matrix.detach().cpu()
    if attn.dim() == 3:
        attn = attn.mean(dim=0)

    trg_len = min(len(trg_tokens), attn.size(0))
    src_len = min(len(src_tokens), attn.size(1))
    attn_np = attn[:trg_len, :src_len].numpy()

    fig_w = max(6.5, src_len * 0.55)
    fig_h = max(5.0, trg_len * 0.45)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    sns.heatmap(
        attn_np,
        xticklabels=src_tokens[:src_len],
        yticklabels=trg_tokens[:trg_len],
        cmap="Blues",
        vmin=0.0,
        vmax=max(float(attn_np.max()), 1e-4),
        cbar_kws={"label": "Attention Weight"},
        linewidths=0.5,
        linecolor="#eeeeee",
        annot=(src_len <= 16 and trg_len <= 16),
        fmt=".2f",
        annot_kws={"size": 8},
        ax=ax,
    )
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="x", rotation=45, labelsize=9)
    ax.tick_params(axis="y", rotation=0, labelsize=9)
    ax.set_xlabel("Source Tokens (English)", fontweight="bold")
    ax.set_ylabel("Predicted Tokens (Vietnamese)", fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=16)
    fig.tight_layout()
    return fig


@torch.no_grad()
def build_multihead_figure(
    model: Transformer,
    src_ids: List[int],
    pred_ids: List[int],
    src_tokens: List[str],
    trg_tokens: List[str],
    cfg: NMTConfig,
) -> Optional[plt.Figure]:
    if len(pred_ids) < 2:
        return None
    device = next(model.parameters()).device
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    trg_input = torch.tensor([[cfg.sos_idx] + pred_ids[:-1]], dtype=torch.long, device=device)
    src_mask = (src_tensor != cfg.pad_idx).unsqueeze(1).unsqueeze(2)
    t_len = trg_input.size(1)
    trg_mask = torch.tril(torch.ones((t_len, t_len), device=device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)

    _, cross_attn = model(src_tensor, trg_input, src_mask, trg_mask)
    heads_attn = cross_attn.squeeze(0).detach().cpu().numpy()

    n_heads = heads_attn.shape[0]
    cols = min(4, n_heads)
    rows = math.ceil(n_heads / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), dpi=140)
    axes = axes.flatten() if n_heads > 1 else [axes]

    for h in range(n_heads):
        ax = axes[h]
        sns.heatmap(
            heads_attn[h, : len(trg_tokens), : len(src_tokens)],
            xticklabels=src_tokens,
            yticklabels=trg_tokens if h % cols == 0 else False,
            cmap="Blues",
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"Head {h + 1}", fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=45, labelsize=7.5)
        ax.tick_params(axis="y", rotation=0, labelsize=7.5)

    fig.suptitle("Transformer Multi-Head Cross-Attention Grid", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def translate_interface(
    en_text: str,
    ckpt_path_str: str,
    decode_method: str,
    beam_size: int,
    length_penalty: float,
):
    if not en_text or not en_text.strip():
        return "Vui lòng nhập một câu tiếng Anh.", "", None, None
    if not ckpt_path_str:
        return (
            "Không tìm thấy file checkpoint trong thư mục `checkpoints/`. "
            "Hãy huấn luyện hoặc tải checkpoint `*_best.pt` vào `checkpoints/`.",
            "",
            None,
            None,
        )

    model, cfg, src_tok, trg_tok = get_or_load_model(ckpt_path_str)
    device = torch.device(cfg.device)

    src_ids = src_tok.encode(en_text, add_special_tokens=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src_tensor != cfg.pad_idx).unsqueeze(1).unsqueeze(2)

    t0 = time.perf_counter()
    if decode_method == "Greedy Search":
        pred_ids, attn_matrix = greedy_decode_sentence(
            model,
            src_tensor,
            src_mask,
            max_len=cfg.max_seq_len,
            sos_idx=cfg.sos_idx,
            eos_idx=cfg.eos_idx,
        )
    else:
        pred_ids, attn_matrix = beam_search_decode(
            model,
            src_tensor,
            src_mask,
            beam_size=int(beam_size),
            max_len=cfg.max_seq_len,
            length_penalty_alpha=float(length_penalty),
            sos_idx=cfg.sos_idx,
            eos_idx=cfg.eos_idx,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_vi = trg_tok.decode(pred_ids, skip_special_tokens=True)
    src_tokens = src_tok.ids_to_tokens(src_ids)
    trg_tokens = trg_tok.ids_to_tokens(pred_ids)

    model_label = Path(ckpt_path_str).stem
    meta_info = (
        f"**Model:** `{model_label}` | **Tokenizer:** `{cfg.tokenizer_type}` | "
        f"**Decoder:** `{decode_method}`"
        + (f" (K={beam_size}, α={length_penalty})" if decode_method == "Beam Search" else "")
        + f" | **Latency:** `{elapsed_ms:.1f} ms` | **Device:** `{cfg.device}`"
    )

    heatmap_fig = build_heatmap_figure(
        src_tokens=src_tokens,
        trg_tokens=trg_tokens,
        attn_matrix=attn_matrix,
        title=f"{model_label} — Cross-Attention Alignment",
    )

    multihead_fig = None
    if isinstance(model, Transformer):
        multihead_fig = build_multihead_figure(
            model=model,
            src_ids=src_ids,
            pred_ids=pred_ids,
            src_tokens=src_tokens,
            trg_tokens=trg_tokens,
            cfg=cfg,
        )

    return pred_vi, meta_info, heatmap_fig, multihead_fig


def create_demo() -> gr.Blocks:
    cfg = NMTConfig()
    available_ckpts = discover_checkpoints(cfg.checkpoint_dir)
    default_ckpt = available_ckpts[0] if available_ckpts else None

    with gr.Blocks(title="En-Vi NMT Demo (Đề tài 8)") as demo:
        gr.Markdown(
            "# Dịch máy Anh–Việt (IWSLT'15) — Seq2Seq Attention vs. Transformer\n"
            "Nhập câu tiếng Anh bất kỳ để dịch sang tiếng Việt và quan sát trực tiếp **bản đồ chú ý (Attention Map)**."
        )

        with gr.Row():
            with gr.Column(scale=2):
                en_input = gr.Textbox(
                    label="Câu nguồn (Tiếng Anh)",
                    placeholder="Nhập câu tiếng Anh cần dịch...",
                    lines=3,
                    value=EXAMPLE_SENTENCES[0][0],
                )
                gr.Examples(
                    examples=EXAMPLE_SENTENCES,
                    inputs=[en_input],
                    label="Câu mẫu minh họa (đảo ngữ, mệnh đề quan hệ, câu dài)",
                )
            with gr.Column(scale=1):
                ckpt_dropdown = gr.Dropdown(
                    choices=available_ckpts,
                    value=default_ckpt,
                    label="Chọn Checkpoint mô hình (checkpoints/*_best.pt)",
                    allow_custom_value=True,
                )
                decode_radio = gr.Radio(
                    choices=["Beam Search", "Greedy Search"],
                    value="Beam Search",
                    label="Chiến lược giải mã",
                )
                beam_slider = gr.Slider(
                    minimum=1, maximum=8, step=1, value=4, label="Beam Size (K)"
                )
                alpha_slider = gr.Slider(
                    minimum=0.0, maximum=1.2, step=0.1, value=0.6, label="Length Penalty (α)"
                )
                run_btn = gr.Button("Dịch & Vẽ Attention Map", variant="primary")

        vi_output = gr.Textbox(label="Câu dịch (Tiếng Việt)", lines=2)
        meta_md = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("2D Cross-Attention Heatmap"):
                heatmap_plot = gr.Plot(label="Source-to-Target Attention Alignment")
            with gr.Tab("Transformer 8-Head Attention Grid"):
                multihead_plot = gr.Plot(label="Multi-Head Attention Specialization")

        run_btn.click(
            fn=translate_interface,
            inputs=[en_input, ckpt_dropdown, decode_radio, beam_slider, alpha_slider],
            outputs=[vi_output, meta_md, heatmap_plot, multihead_plot],
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch En-Vi NMT Gradio Demo")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = create_demo()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
