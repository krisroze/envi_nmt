# decoding.py
from pathlib import Path
from typing import Any, List, Optional, Tuple

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F

from configs import NMTConfig
from dataset import UnifiedTokenizer, create_masks
from models.base_model import BaseNMTModel


# =====================================================================
# 1. HELPER FOR BEAM STATE REORDERING (LSTM & TRANSFORMER AGNOSTIC)
# =====================================================================

def _reorder_beam_state(state: Any, beam_indices: torch.Tensor) -> Any:
    """
    Reorders encoder/decoder states across active beams without requiring
    architecture-specific if/else branches in Beam Search.
      - Transformer memory: Tensor of shape [beam_size, src_len, d_model] (batch dim = 0)
      - LSTM state tuple:   (encoder_outputs, (hidden, cell)) where
                            encoder_outputs is [beam_size, src_len, d_model] (batch dim = 0)
                            and hidden, cell are [num_layers, beam_size, d_model] (batch dim = 1)
    """
    if state is None:
        return None
    if isinstance(state, torch.Tensor):
        return state.index_select(0, beam_indices)
    if isinstance(state, tuple):
        # Check if this is LSTM (encoder_outputs, (hidden, cell))
        if (
            len(state) == 2
            and isinstance(state[0], torch.Tensor)
            and isinstance(state[1], tuple)
        ):
            enc_out, (h, c) = state
            return (
                enc_out.index_select(0, beam_indices),
                (h.index_select(1, beam_indices), c.index_select(1, beam_indices)),
            )
        return tuple(_reorder_beam_state(s, beam_indices) for s in state)
    return state


# =====================================================================
# 2. BATCHED GREEDY SEARCH (FOR FAST SACREBLEU VALIDATION)
# =====================================================================

@torch.no_grad()
def greedy_decode_batch(
    model: BaseNMTModel,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int = 100,
    sos_idx: int = 1,
    eos_idx: int = 2,
) -> List[List[int]]:
    """
    Vectorized greedy decoding over a full batch of source sentences.

    Args:
        model:    BaseNMTModel (Seq2SeqLSTM or Transformer)
        src:      # [batch_size, src_len]
        src_mask: # [batch_size, 1, 1, src_len]
        max_len:  Maximum generation steps
    Returns:
        List of predicted token ID lists (excluding <sos>, truncated at <eos>)
    """
    model.eval()
    batch_size = src.size(0)
    device = src.device

    # 1. Encode source batch once
    encoder_states = model.encode(src, src_mask)

    # 2. Initialize decoder input with <sos>: [batch_size, 1]
    ys = torch.full((batch_size, 1), sos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

    for _ in range(max_len):
        # Causal mask for current prefix length: [batch_size, 1, cur_len, cur_len]
        cur_len = ys.size(1)
        trg_mask = torch.tril(
            torch.ones((cur_len, cur_len), device=device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)

        # Decode one step:
        # step_logits: [batch_size, trg_vocab_size]
        # step_attn:   [batch_size, src_len]
        step_logits, _, encoder_states = model.decode_step(
            prev_tokens=ys,
            encoder_states=encoder_states,
            src_mask=src_mask,
            trg_mask=trg_mask,
        )

        next_tokens = step_logits.argmax(dim=-1, keepdim=True)  # [batch_size, 1]
        ys = torch.cat([ys, next_tokens], dim=1)                # [batch_size, cur_len + 1]

        finished |= (next_tokens.squeeze(1) == eos_idx)
        if finished.all():
            break

    # Strip leading <sos> token: [batch_size, generated_len]
    pred_id_lists = ys[:, 1:].tolist()
    return pred_id_lists


# =====================================================================
# 3. SINGLE-SENTENCE GREEDY & BEAM SEARCH (WITH ATTENTION EXTRACTION)
# =====================================================================

@torch.no_grad()
def greedy_decode_sentence(
    model: BaseNMTModel,
    src_tensor: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int = 100,
    sos_idx: int = 1,
    eos_idx: int = 2,
) -> Tuple[List[int], torch.Tensor]:
    """
    Decodes a single sentence (batch_size = 1) using Greedy Search and collects
    the 2D source-to-target attention matrix.

    Args:
        src_tensor: # [1, src_len]
        src_mask:   # [1, 1, 1, src_len]
    Returns:
        pred_ids:   List[int] of generated target token IDs (including <eos>)
        attn_matrix:# [trg_len, src_len] on CPU
    """
    model.eval()
    device = src_tensor.device
    encoder_states = model.encode(src_tensor, src_mask)

    ys = torch.tensor([[sos_idx]], dtype=torch.long, device=device)  # [1, 1]
    attentions = []

    for _ in range(max_len):
        cur_len = ys.size(1)
        trg_mask = torch.tril(
            torch.ones((cur_len, cur_len), device=device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)

        # step_logits: [1, vocab_size], step_attn: [1, src_len]
        step_logits, step_attn, encoder_states = model.decode_step(
            prev_tokens=ys,
            encoder_states=encoder_states,
            src_mask=src_mask,
            trg_mask=trg_mask,
        )

        next_token = step_logits.argmax(dim=-1).item()
        ys = torch.cat(
            [ys, torch.tensor([[next_token]], dtype=torch.long, device=device)], dim=1
        )
        attentions.append(step_attn.squeeze(0).detach().cpu())  # [src_len]

        if next_token == eos_idx:
            break

    pred_ids = ys[0, 1:].tolist()                  # [trg_len]
    attn_matrix = torch.stack(attentions, dim=0)   # [trg_len, src_len]
    return pred_ids, attn_matrix


@torch.no_grad()
def beam_search_decode(
    model: BaseNMTModel,
    src_tensor: torch.Tensor,
    src_mask: torch.Tensor,
    beam_size: int = 4,
    max_len: int = 100,
    length_penalty_alpha: float = 0.6,
    sos_idx: int = 1,
    eos_idx: int = 2,
) -> Tuple[List[int], torch.Tensor]:
    """
    Vectorized Beam Search for a single source sentence (src_tensor: [1, src_len]).
    Uses Wu et al. (2016) length normalization and tracks the exact 2D attention
    alignment matrix for the winning beam hypothesis.

    Args:
        src_tensor:           # [1, src_len]
        src_mask:             # [1, 1, 1, src_len]
        beam_size:            Number of active beams (K)
        length_penalty_alpha: Length normalization exponent (0.6 standard)
    Returns:
        best_pred_ids:        List[int] of generated target token IDs (including <eos>)
        best_attn_matrix:     # [trg_len, src_len] on CPU
    """
    model.eval()
    device = src_tensor.device
    src_len = src_tensor.size(1)

    # 1. Encode single source sentence: batch_size = 1
    encoder_states = model.encode(src_tensor, src_mask)

    # First decoding step from <sos> (batch_size = 1)
    ys = torch.tensor([[sos_idx]], dtype=torch.long, device=device)  # [1, 1]
    trg_mask = torch.ones((1, 1, 1, 1), device=device, dtype=torch.bool)

    # step_logits: [1, vocab_size], step_attn: [1, src_len]
    step_logits, step_attn, encoder_states = model.decode_step(
        prev_tokens=ys,
        encoder_states=encoder_states,
        src_mask=src_mask,
        trg_mask=trg_mask,
    )
    log_probs = F.log_softmax(step_logits, dim=-1)  # [1, vocab_size]
    vocab_size = log_probs.size(-1)

    # Pick top-K initial tokens: [1, beam_size]
    topk_log_probs, topk_ids = log_probs.topk(beam_size, dim=-1)

    # Expand states and masks to [beam_size, ...]
    beam_indices = torch.zeros(beam_size, dtype=torch.long, device=device)
    encoder_states = _reorder_beam_state(encoder_states, beam_indices)
    src_mask_expanded = src_mask.expand(beam_size, -1, -1, -1)  # [beam_size, 1, 1, src_len]

    # Construct active beam tensors:
    # seqs:        [beam_size, 2] (<sos>, first_token)
    # scores:      [beam_size]
    # attn_traces: [beam_size, 1, src_len]
    seqs = torch.cat(
        [
            torch.full((beam_size, 1), sos_idx, dtype=torch.long, device=device),
            topk_ids.view(beam_size, 1),
        ],
        dim=1,
    )
    scores = topk_log_probs.view(beam_size)
    attn_traces = step_attn.expand(beam_size, -1).unsqueeze(1).detach().cpu()  # [beam_size, 1, src_len]

    completed_hypotheses: List[Tuple[float, List[int], torch.Tensor]] = []

    # Check if any beam immediately generated <eos> at step 1
    for b in range(beam_size):
        if seqs[b, -1].item() == eos_idx:
            completed_hypotheses.append(
                (scores[b].item(), seqs[b, 1:].tolist(), attn_traces[b])
            )
            scores[b] = -1e9  # Mask out finished beam

    # 2. Main Beam Search loop for steps 2 ... max_len
    for _ in range(1, max_len):
        if len(completed_hypotheses) >= beam_size:
            break

        cur_len = seqs.size(1)
        trg_mask = torch.tril(
            torch.ones((cur_len, cur_len), device=device, dtype=torch.bool)
        ).unsqueeze(0).unsqueeze(0)  # [1, 1, cur_len, cur_len]

        # step_logits: [beam_size, vocab_size], step_attn: [beam_size, src_len]
        step_logits, step_attn, encoder_states = model.decode_step(
            prev_tokens=seqs,
            encoder_states=encoder_states,
            src_mask=src_mask_expanded,
            trg_mask=trg_mask,
        )
        log_probs = F.log_softmax(step_logits, dim=-1)  # [beam_size, vocab_size]

        # Candidate cumulative scores: [beam_size, vocab_size]
        candidate_scores = scores.unsqueeze(1) + log_probs

        # Flatten and pick top 2*beam_size candidates so we still have K active beams
        # even if some top candidates terminate with <eos>
        flat_scores = candidate_scores.view(-1)  # [beam_size * vocab_size]
        top_scores, top_flat_indices = flat_scores.topk(min(2 * beam_size, flat_scores.numel()))

        next_beam_indices = top_flat_indices // vocab_size
        next_token_ids = top_flat_indices % vocab_size

        new_seqs = []
        new_scores = []
        new_attns = []
        kept_parent_beams = []

        for score_val, parent_idx, token_id in zip(
            top_scores.tolist(), next_beam_indices.tolist(), next_token_ids.tolist()
        ):
            if score_val <= -1e8:
                continue

            parent_seq = seqs[parent_idx]
            parent_attn = attn_traces[parent_idx]  # [cur_len - 1, src_len]
            cur_step_attn = step_attn[parent_idx].detach().cpu().unsqueeze(0)  # [1, src_len]
            updated_attn = torch.cat([parent_attn, cur_step_attn], dim=0)      # [cur_len, src_len]

            extended_seq = torch.cat(
                [parent_seq, torch.tensor([token_id], dtype=torch.long, device=device)]
            )

            if token_id == eos_idx:
                # Apply Wu et al. (2016) length normalization penalty
                gen_len = extended_seq.size(0) - 1  # Exclude <sos>
                lp = ((5.0 + gen_len) / 6.0) ** length_penalty_alpha
                norm_score = score_val / lp
                completed_hypotheses.append(
                    (norm_score, extended_seq[1:].tolist(), updated_attn)
                )
            else:
                new_seqs.append(extended_seq)
                new_scores.append(score_val)
                new_attns.append(updated_attn)
                kept_parent_beams.append(parent_idx)

            if len(new_seqs) == beam_size:
                break

        if not new_seqs:
            break

        # Pad or keep active beams aligned to current active count
        active_k = len(new_seqs)
        seqs = torch.stack(new_seqs, dim=0)                                     # [active_k, cur_len + 1]
        scores = torch.tensor(new_scores, dtype=torch.float, device=device)     # [active_k]
        attn_traces = torch.stack(new_attns, dim=0)                             # [active_k, cur_len, src_len]

        parent_tensor = torch.tensor(kept_parent_beams, dtype=torch.long, device=device)
        encoder_states = _reorder_beam_state(encoder_states, parent_tensor)
        src_mask_expanded = src_mask.expand(active_k, -1, -1, -1)

    # 3. If no beam hit <eos>, fallback to current active beams with length penalty
    if not completed_hypotheses:
        for b in range(seqs.size(0)):
            gen_len = seqs[b].size(0) - 1
            lp = ((5.0 + gen_len) / 6.0) ** length_penalty_alpha
            completed_hypotheses.append(
                (scores[b].item() / lp, seqs[b, 1:].tolist(), attn_traces[b])
            )

    # Sort completed hypotheses by normalized score (descending)
    completed_hypotheses.sort(key=lambda x: x[0], reverse=True)
    _, best_pred_ids, best_attn_matrix = completed_hypotheses[0]

    return best_pred_ids, best_attn_matrix


# =====================================================================
# 4. 2D SOURCE-TO-TARGET ATTENTION HEATMAP VISUALIZER
# =====================================================================

def plot_attention_heatmap(
    src_tokens: List[str],
    trg_tokens: List[str],
    attention_matrix: torch.Tensor,
    title: str = "Source-to-Target Attention Alignment (En -> Vi)",
    save_path: Optional[Path] = None,
    show_plot: bool = False,
) -> None:
    """
    Plots a publication-ready 2D Attention Heatmap aligning English source tokens
    (X-axis) and Vietnamese target tokens (Y-axis).

    Args:
        src_tokens:       List of source subword/word tokens (len = src_len)
        trg_tokens:       List of generated target tokens (len = trg_len)
        attention_matrix: # [trg_len, src_len] (or [n_heads, trg_len, src_len])
        title:            Plot title
        save_path:        Optional file path (.png or .pdf) to save the figure
        show_plot:        Whether to call plt.show()
    """
    if isinstance(attention_matrix, torch.Tensor):
        attn = attention_matrix.detach().cpu()
    else:
        attn = torch.tensor(attention_matrix)

    # If multi-head attention [n_heads, trg_len, src_len] is passed, average over heads
    if attn.dim() == 3:
        attn = attn.mean(dim=0)

    # Slice to exact token lengths in case of any padding
    trg_len = min(len(trg_tokens), attn.size(0))
    src_len = min(len(src_tokens), attn.size(1))
    attn = attn[:trg_len, :src_len].numpy()
    src_labels = src_tokens[:src_len]
    trg_labels = trg_tokens[:trg_len]

    # Dynamically size figure based on sentence lengths
    fig_w = max(6.5, src_len * 0.55)
    fig_h = max(5.5, trg_len * 0.45)

    plt.figure(figsize=(fig_w, fig_h), dpi=200)
    ax = sns.heatmap(
        attn,
        xticklabels=src_labels,
        yticklabels=trg_labels,
        cmap="Blues",
        vmin=0.0,
        vmax=max(float(attn.max()), 1e-4),
        cbar_kws={"label": "Attention Weight"},
        linewidths=0.5,
        linecolor="#eeeeee",
        annot=(src_len <= 18 and trg_len <= 18),  # Auto-annotate numbers on short sentences
        fmt=".2f",
        annot_kws={"size": 8},
    )

    # Place English source tokens at the top for intuitive reading
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    plt.xticks(rotation=45, ha="left", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)

    plt.xlabel("Source Sentence (English)", fontsize=11, fontweight="bold", labelpad=10)
    plt.ylabel("Predicted Translation (Vietnamese)", fontsize=11, fontweight="bold", labelpad=10)
    plt.title(title, fontsize=12, fontweight="bold", pad=20)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved 2D Attention Heatmap to {save_path}")

    if show_plot:
        plt.show()
    plt.close()


@torch.no_grad()
def translate_and_visualize(
    model: BaseNMTModel,
    src_sentence: str,
    src_tokenizer: UnifiedTokenizer,
    trg_tokenizer: UnifiedTokenizer,
    cfg: NMTConfig,
    decode_method: str = "beam",
    beam_size: int = 4,
    save_path: Optional[Path] = None,
    show_plot: bool = False,
) -> Tuple[str, torch.Tensor]:
    """
    End-to-end single-sentence inference:
      1. Tokenizes raw English sentence
      2. Decodes into Vietnamese via Greedy or Beam Search
      3. Detokenizes into clean Vietnamese text
      4. Plots the 2D Source-to-Target Attention Heatmap
    """
    device = torch.device(cfg.device)
    model.eval()

    src_ids = src_tokenizer.encode(src_sentence, add_special_tokens=True)
    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)  # [1, src_len]
    src_mask = (src_tensor != cfg.pad_idx).unsqueeze(1).unsqueeze(2)       # [1, 1, 1, src_len]

    if decode_method.lower() == "greedy":
        pred_ids, attn_matrix = greedy_decode_sentence(
            model,
            src_tensor,
            src_mask,
            max_len=cfg.max_seq_len,
            sos_idx=cfg.sos_idx,
            eos_idx=cfg.eos_idx,
        )
    elif decode_method.lower() == "beam":
        pred_ids, attn_matrix = beam_search_decode(
            model,
            src_tensor,
            src_mask,
            beam_size=beam_size,
            max_len=cfg.max_seq_len,
            sos_idx=cfg.sos_idx,
            eos_idx=cfg.eos_idx,
        )
    else:
        raise ValueError(f"Unsupported decode_method: {decode_method}")

    pred_vi_text = trg_tokenizer.decode(pred_ids, skip_special_tokens=True)
    src_tokens = src_tokenizer.ids_to_tokens(src_ids)
    trg_tokens = trg_tokenizer.ids_to_tokens(pred_ids)

    if save_path is not None or show_plot:
        title = f"{cfg.model_type.upper()} ({decode_method.capitalize()} Search) Attention Alignment"
        plot_attention_heatmap(
            src_tokens=src_tokens,
            trg_tokens=trg_tokens,
            attention_matrix=attn_matrix,
            title=title,
            save_path=save_path,
            show_plot=show_plot,
        )

    return pred_vi_text, attn_matrix