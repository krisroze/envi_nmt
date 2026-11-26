# visualize_attention.py
"""
Advanced Source-to-Target Attention Visualization for ACL Report (Topic 8).
Generates:
  1. Per-sentence 2D Attention Heatmaps across linguistically diverse En->Vi sentences
     (including adjective-noun syntactic inversion and relative clauses).
  2. Side-by-side comparison figures (BiLSTM-Attention vs. Transformer) when both
     checkpoints are provided.
  3. 8-Head Cross-Attention specialization grids for Transformer checkpoints.
"""
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import seaborn as sns
import torch

from configs import NMTConfig
from dataset import UnifiedTokenizer, build_dataloaders
from decoding import beam_search_decode, greedy_decode_sentence, plot_attention_heatmap
from models.seq2seq_lstm import Seq2SeqLSTM
from models.transformer import Transformer, plot_multihead_attention


CURATED_SENTENCES: List[Tuple[str, str]] = [
    (
        "s1_benchmark",
        "When I was little, I thought my country was the best on the planet.",
    ),
    (
        "s2_inversion",
        "The intelligent young student read an interesting book about Vietnamese history.",
    ),
    (
        "s3_relative",
        "The scientist who discovered this new medicine won an international award last year.",
    ),
    (
        "s4_ted_short",
        "Thank you very much for giving me this opportunity today.",
    ),
]


def load_model_from_checkpoint(ckpt_path: Path, device: torch.device):
    """Loads model, config, and matching tokenizers from a saved NMTTrainer checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg: NMTConfig = ckpt["config"]
    cfg.device = str(device)

    _, _, _, src_tok, trg_tok = build_dataloaders(cfg)
    if cfg.model_type.lower() == "seq2seq_lstm":
        model = Seq2SeqLSTM(src_tok.vocab_size, trg_tok.vocab_size, cfg).to(device)
    elif cfg.model_type.lower() == "transformer":
        model = Transformer(src_tok.vocab_size, trg_tok.vocab_size, cfg).to(device)
    else:
        raise ValueError(f"Unsupported model_type in checkpoint: {cfg.model_type}")

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg, src_tok, trg_tok


@torch.no_grad()
def decode_with_attention(
    model,
    src_sentence: str,
    src_tok: UnifiedTokenizer,
    trg_tok: UnifiedTokenizer,
    cfg: NMTConfig,
    decode_method: str = "beam",
    beam_size: int = 4,
) -> Tuple[str, List[str], List[str], torch.Tensor]:
    device = torch.device(cfg.device)
    src_ids = src_tok.encode(src_sentence, add_special_tokens=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_mask = (src_tensor != cfg.pad_idx).unsqueeze(1).unsqueeze(2)

    if decode_method == "greedy":
        pred_ids, attn = greedy_decode_sentence(
            model, src_tensor, src_mask, max_len=cfg.max_seq_len,
            sos_idx=cfg.sos_idx, eos_idx=cfg.eos_idx,
        )
    else:
        pred_ids, attn = beam_search_decode(
            model, src_tensor, src_mask, beam_size=beam_size,
            max_len=cfg.max_seq_len, sos_idx=cfg.sos_idx, eos_idx=cfg.eos_idx,
        )

    pred_text = trg_tok.decode(pred_ids, skip_special_tokens=True)
    src_tokens = src_tok.ids_to_tokens(src_ids)
    trg_tokens = trg_tok.ids_to_tokens(pred_ids)
    return pred_text, src_tokens, trg_tokens, attn


def plot_side_by_side_attention(
    left_title: str,
    left_src: List[str],
    left_trg: List[str],
    left_attn: torch.Tensor,
    right_title: str,
    right_src: List[str],
    right_trg: List[str],
    right_attn: torch.Tensor,
    suptitle: str,
    save_path: Path,
) -> None:
    """Plots BiLSTM-Attention and Transformer heatmaps side by side for ACL report."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=200)

    panels = [
        (axes[0], left_title, left_src, left_trg, left_attn),
        (axes[1], right_title, right_src, right_trg, right_attn),
    ]
    for ax, title, s_toks, t_toks, mat in panels:
        arr = mat.detach().cpu()
        if arr.dim() == 3:
            arr = arr.mean(dim=0)
        t_len = min(len(t_toks), arr.size(0))
        s_len = min(len(s_toks), arr.size(1))
        arr_np = arr[:t_len, :s_len].numpy()

        sns.heatmap(
            arr_np,
            xticklabels=s_toks[:s_len],
            yticklabels=t_toks[:t_len],
            cmap="Blues",
            vmin=0.0,
            vmax=max(float(arr_np.max()), 1e-4),
            cbar=True,
            linewidths=0.4,
            linecolor="#eeeeee",
            ax=ax,
        )
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.tick_params(axis="x", rotation=45, labelsize=8.5)
        ax.tick_params(axis="y", rotation=0, labelsize=8.5)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=14)

    plt.suptitle(suptitle, fontsize=12.5, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[Visualizer] Saved side-by-side comparison to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate Attention Visualizations for ACL Report")
    parser.add_argument("--lstm_ckpt", type=str, default=None, help="Path to BiLSTM-Attention best checkpoint (.pt)")
    parser.add_argument("--transformer_ckpt", type=str, default=None, help="Path to Transformer best checkpoint (.pt)")
    parser.add_argument("--decode_method", type=str, default="beam", choices=["greedy", "beam"])
    parser.add_argument("--beam_size", type=int, default=4)
    parser.add_argument("--sentence", type=str, default=None, help="Optional single custom English sentence")
    args = parser.parse_args()

    cfg_default = NMTConfig()
    device = torch.device(cfg_default.device)
    out_dir = cfg_default.root_dir / "outputs" / "attention_gallery"
    out_dir.mkdir(parents=True, exist_ok=True)

    sentences = [("custom", args.sentence)] if args.sentence else CURATED_SENTENCES

    loaded: Dict[str, tuple] = {}
    if args.lstm_ckpt:
        loaded["lstm"] = load_model_from_checkpoint(Path(args.lstm_ckpt), device)
    if args.transformer_ckpt:
        loaded["transformer"] = load_model_from_checkpoint(Path(args.transformer_ckpt), device)

    if not loaded:
        # Auto-discover default best checkpoints
        for key, pattern in [("lstm", "seq2seq_lstm_*_best.pt"), ("transformer", "transformer_bpe_best.pt")]:
            matches = sorted(cfg_default.checkpoint_dir.glob(pattern))
            if matches:
                print(f"[Auto] Found {key} checkpoint: {matches[0].name}")
                loaded[key] = load_model_from_checkpoint(matches[0], device)

    if not loaded:
        raise FileNotFoundError(
            f"No checkpoints found in {cfg_default.checkpoint_dir}. "
            "Pass --lstm_ckpt and/or --transformer_ckpt explicitly."
        )

    for tag, sent in sentences:
        print("\n" + "=" * 70)
        print(f"[{tag}] Source (En): {sent}")
        decoded_cache = {}

        for key, (model, cfg, src_tok, trg_tok) in loaded.items():
            pred_vi, s_toks, t_toks, attn = decode_with_attention(
                model, sent, src_tok, trg_tok, cfg,
                decode_method=args.decode_method, beam_size=args.beam_size,
            )
            decoded_cache[key] = (pred_vi, s_toks, t_toks, attn, cfg)
            print(f"  -> {key.upper():11s}: {pred_vi}")

            plot_attention_heatmap(
                src_tokens=s_toks,
                trg_tokens=t_toks,
                attention_matrix=attn,
                title=f"{key.upper()} ({cfg.tokenizer_type.upper()}) — {tag}",
                save_path=out_dir / f"attn_{key}_{tag}.png",
            )

            if isinstance(model, Transformer):
                src_ids = src_tok.encode(sent, add_special_tokens=True)
                pred_ids = trg_tok.encode(pred_vi, add_special_tokens=True)[1:]
                if pred_ids:
                    plot_multihead_attention(
                        model=model,
                        src_ids=src_ids,
                        pred_ids=pred_ids,
                        src_tokens=src_tok.ids_to_tokens(src_ids),
                        trg_tokens=trg_tok.ids_to_tokens(pred_ids),
                        save_path=out_dir / f"multihead_{key}_{tag}.png",
                    )

        if "lstm" in decoded_cache and "transformer" in decoded_cache:
            l_pred, l_src, l_trg, l_attn, l_cfg = decoded_cache["lstm"]
            r_pred, r_src, r_trg, r_attn, r_cfg = decoded_cache["transformer"]
            plot_side_by_side_attention(
                left_title=f"BiLSTM + {l_cfg.attn_type.capitalize()} ({l_cfg.tokenizer_type.upper()})",
                left_src=l_src,
                left_trg=l_trg,
                left_attn=l_attn,
                right_title=f"Transformer ({r_cfg.tokenizer_type.upper()})",
                right_src=r_src,
                right_trg=r_trg,
                right_attn=r_attn,
                suptitle=f"Attention Alignment Comparison: \"{sent}\"",
                save_path=out_dir / f"compare_lstm_vs_transformer_{tag}.png",
            )


if __name__ == "__main__":
    main()
