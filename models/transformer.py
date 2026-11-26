# models/transformer.py
import math
from pathlib import Path
from typing import Optional, Tuple, List

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import NMTConfig
from models.base_model import BaseNMTModel


# =====================================================================
# 1. SINUSOIDAL POSITIONAL ENCODING
# =====================================================================

class PositionalEncoding(nn.Module):
    """
    Injects sinusoidal position information into token embeddings:
        PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)                           # [max_len, d_model]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )                                                            # [d_model // 2]

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)                                         # [1, max_len, d_model]

        # Register as non-learnable buffer saved with state_dict
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: # [batch_size, seq_len, d_model]
        Returns:
            x + pe: # [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


# =====================================================================
# 2. SCALED DOT-PRODUCT & MULTI-HEAD ATTENTION (FROM SCRATCH)
# =====================================================================

class ScaledDotProductAttention(nn.Module):
    """
    Computes Scaled Dot-Product Attention explicitly and returns both
    the context tensor and the attention weight matrix.
    """

    def __init__(self, d_k: int, dropout: float = 0.1):
        super().__init__()
        self.scale = math.sqrt(d_k)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q:    # [batch_size, n_heads, len_q, d_k]
            k:    # [batch_size, n_heads, len_k, d_k]
            v:    # [batch_size, n_heads, len_k, d_k]
            mask: # Broadcastable boolean mask (e.g. [B, 1, 1, len_k] or [B, 1, len_q, len_k])
        Returns:
            output:       # [batch_size, n_heads, len_q, d_k]
            attn_weights: # [batch_size, n_heads, len_q, len_k]
        """
        # 1. Compute scaled dot-product scores: [B, n_heads, len_q, len_k]
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # 2. Apply boolean mask (-1e4 is safe for both FP16 and FP32)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e4)

        # 3. Softmax & dropout
        attn_weights = F.softmax(scores, dim=-1)          # [B, n_heads, len_q, len_k]
        attn_dropped = self.dropout(attn_weights)

        # 4. Weighted sum over values: [B, n_heads, len_q, d_k]
        output = torch.matmul(attn_dropped, v)
        return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Explicit Multi-Head Attention module without black-box wrappers so
    per-head attention matrices [B, n_heads, len_q, len_k] are always accessible.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(self.d_k, dropout=dropout)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            q:    # [batch_size, len_q, d_model]
            k:    # [batch_size, len_k, d_model]
            v:    # [batch_size, len_k, d_model]
            mask: # [batch_size, 1, 1, len_k] or [batch_size, 1, len_q, len_k]
        Returns:
            out:          # [batch_size, len_q, d_model]
            attn_weights: # [batch_size, n_heads, len_q, len_k]
        """
        batch_size = q.size(0)

        # 1. Linear projections & split into heads: [B, n_heads, seq_len, d_k]
        q_proj = self.W_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        k_proj = self.W_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        v_proj = self.W_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)

        # 2. Scaled Dot-Product Attention:
        # context: [B, n_heads, len_q, d_k], attn_weights: [B, n_heads, len_q, len_k]
        context, attn_weights = self.attention(q_proj, k_proj, v_proj, mask=mask)

        # 3. Concatenate heads back to [B, len_q, d_model]
        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.d_model)
        )

        # 4. Final output linear projection
        out = self.dropout(self.W_o(context))  # [B, len_q, d_model]
        return out, attn_weights


# =====================================================================
# 3. POSITION-WISE FEED-FORWARD & ENCODER / DECODER LAYERS
# =====================================================================

class PositionwiseFeedForward(nn.Module):
    """
    FFN(x) = max(0, x * W_1 + b_1) * W_2 + b_2
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, d_model]
        return self.dropout(self.fc2(self.dropout(F.relu(self.fc1(x)))))


class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder Layer (Pre-LayerNorm architecture for fast,
    stable convergence on single-GPU setups).
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self, x: torch.Tensor, src_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:        # [batch_size, src_len, d_model]
            src_mask: # [batch_size, 1, 1, src_len]
        Returns:
            x:         # [batch_size, src_len, d_model]
            self_attn: # [batch_size, n_heads, src_len, src_len]
        """
        # Sublayer 1: Multi-Head Self-Attention
        norm_x = self.norm1(x)
        attn_out, self_attn = self.self_attn(norm_x, norm_x, norm_x, mask=src_mask)
        x = x + attn_out

        # Sublayer 2: Position-wise FFN
        x = x + self.ffn(self.norm2(x))
        return x, self_attn


class DecoderLayer(nn.Module):
    """
    Single Transformer Decoder Layer with:
      1. Masked Multi-Head Self-Attention
      2. Encoder-Decoder Cross-Attention (returns explicit alignment weights)
      3. Position-wise Feed-Forward Network
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)

        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = PositionwiseFeedForward(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x:        # [batch_size, trg_len, d_model]
            memory:   # [batch_size, src_len, d_model] (Encoder output)
            src_mask: # [batch_size, 1, 1, src_len]
            trg_mask: # [batch_size, 1, trg_len, trg_len]
        Returns:
            x:          # [batch_size, trg_len, d_model]
            self_attn:  # [batch_size, n_heads, trg_len, trg_len]
            cross_attn: # [batch_size, n_heads, trg_len, src_len]
        """
        # Sublayer 1: Masked Self-Attention
        norm_x = self.norm1(x)
        self_attn_out, self_attn = self.self_attn(norm_x, norm_x, norm_x, mask=trg_mask)
        x = x + self_attn_out

        # Sublayer 2: Source-to-Target Cross-Attention
        norm_x = self.norm2(x)
        cross_attn_out, cross_attn = self.cross_attn(
            q=norm_x, k=memory, v=memory, mask=src_mask
        )
        x = x + cross_attn_out

        # Sublayer 3: Position-wise FFN
        x = x + self.ffn(self.norm3(x))
        return x, self_attn, cross_attn


# =====================================================================
# 4. FULL TRANSFORMER MODEL (INHERITING BASENMTMODEL)
# =====================================================================

class Transformer(BaseNMTModel):
    """
    Custom Transformer built from scratch adhering to BaseNMTModel:
      - encode(src, src_mask) -> memory [B, src_len, d_model]
      - decode_step(prev_tokens, memory, src_mask, trg_mask) -> (step_logits, step_attn, memory)
      - forward(src, trg_input, src_mask, trg_mask) -> (logits, cross_attn_weights)
    """

    def __init__(
        self,
        src_vocab_size: int,
        trg_vocab_size: int,
        cfg: NMTConfig,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.scale = math.sqrt(cfg.d_model)
        self.pad_idx = cfg.pad_idx
        self.use_pos_enc = cfg.use_pos_enc
        self.emb_dropout = nn.Dropout(p=cfg.dropout)

        # --- Token Embeddings & Positional Encoding ---
        self.src_embedding = nn.Embedding(
            src_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx
        )
        self.trg_embedding = nn.Embedding(
            trg_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx
        )
        self.pos_encoding = PositionalEncoding(
            cfg.d_model, dropout=cfg.dropout, max_len=5000
        )

        # --- Encoder & Decoder Stacks ---
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.encoder_norm = nn.LayerNorm(cfg.d_model)

        self.decoder_layers = nn.ModuleList([
            DecoderLayer(cfg.d_model, cfg.n_heads, cfg.d_ff, dropout=cfg.dropout)
            for _ in range(cfg.num_layers)
        ])
        self.decoder_norm = nn.LayerNorm(cfg.d_model)

        # --- Final Vocabulary Projection ---
        self.fc_out = nn.Linear(cfg.d_model, trg_vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # Ensure <pad> embeddings start at zero
        with torch.no_grad():
            self.src_embedding.weight[self.pad_idx].fill_(0.0)
            self.trg_embedding.weight[self.pad_idx].fill_(0.0)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        """
        Encodes the English source sequence into contextualized memory states.

        Args:
            src:      # [batch_size, src_len]
            src_mask: # [batch_size, 1, 1, src_len]
        Returns:
            memory:   # [batch_size, src_len, d_model]
        """
        x = self.src_embedding(src) * self.scale       # [B, src_len, d_model]
        x = self.pos_encoding(x) if self.use_pos_enc else self.emb_dropout(x)

        for layer in self.encoder_layers:
            x, _ = layer(x, src_mask)

        memory = self.encoder_norm(x)                  # [B, src_len, d_model]
        return memory

    def decode_prefix(
        self,
        trg_input: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Runs the Decoder stack over a target prefix tensor.

        Returns:
            dec_out:    # [batch_size, trg_len, d_model]
            cross_attn: # [batch_size, n_heads, trg_len, src_len] (from final layer)
        """
        x = self.trg_embedding(trg_input) * self.scale  # [B, trg_len, d_model]
        x = self.pos_encoding(x) if self.use_pos_enc else self.emb_dropout(x)

        cross_attn = None
        for layer in self.decoder_layers:
            x, _, cross_attn = layer(x, memory, src_mask, trg_mask)

        dec_out = self.decoder_norm(x)                  # [B, trg_len, d_model]
        return dec_out, cross_attn

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        encoder_states: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Executes a causal decoding step over the generated prefix `prev_tokens`
        for Greedy Search and Beam Search.

        Args:
            prev_tokens:    # [batch_size, cur_len]
            encoder_states: # [batch_size, src_len, d_model] (memory)
            src_mask:       # [batch_size, 1, 1, src_len]
            trg_mask:       # [batch_size, 1, cur_len, cur_len] (optional)
        Returns:
            step_logits:    # [batch_size, trg_vocab_size]
            step_attn:      # [batch_size, src_len] (head-averaged cross-attention for last step)
            encoder_states: # [batch_size, src_len, d_model] (unchanged memory)
        """
        cur_len = prev_tokens.size(1)
        if trg_mask is None:
            trg_mask = torch.tril(
                torch.ones((cur_len, cur_len), device=prev_tokens.device, dtype=torch.bool)
            ).unsqueeze(0).unsqueeze(0)  # [1, 1, cur_len, cur_len]

        # dec_out: [B, cur_len, d_model], cross_attn: [B, n_heads, cur_len, src_len]
        dec_out, cross_attn = self.decode_prefix(
            prev_tokens, encoder_states, src_mask, trg_mask
        )

        # Logits for the latest position (-1): [B, trg_vocab_size]
        step_logits = self.fc_out(dec_out[:, -1, :])

        # Head-averaged cross-attention for the latest position (-1): [B, src_len]
        step_attn = cross_attn[:, :, -1, :].mean(dim=1)

        return step_logits, step_attn, encoder_states

    def forward(
        self,
        src: torch.Tensor,
        trg_input: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full parallel training forward pass.

        Args:
            src:       # [batch_size, src_len]
            trg_input: # [batch_size, trg_len]
            src_mask:  # [batch_size, 1, 1, src_len]
            trg_mask:  # [batch_size, 1, trg_len, trg_len]
        Returns:
            logits:     # [batch_size, trg_len, trg_vocab_size]
            cross_attn: # [batch_size, n_heads, trg_len, src_len]
        """
        memory = self.encode(src, src_mask)                             # [B, S, D]
        dec_out, cross_attn = self.decode_prefix(
            trg_input, memory, src_mask, trg_mask
        )                                                               # [B, T, D], [B, H, T, S]
        logits = self.fc_out(dec_out)                                   # [B, T, V]
        return logits, cross_attn


# =====================================================================
# 5. BONUS: MULTI-HEAD ATTENTION GRID VISUALIZER FOR REPORT
# =====================================================================

@torch.no_grad()
def plot_multihead_attention(
    model: Transformer,
    src_ids: List[int],
    pred_ids: List[int],
    src_tokens: List[str],
    trg_tokens: List[str],
    pad_idx: int = 0,
    sos_idx: int = 1,
    save_path: Optional[Path] = None,
) -> None:
    """
    Extracts the 4D cross-attention tensor [1, n_heads, trg_len, src_len] from the
    final Transformer Decoder layer and plots all attention heads in a 2x4 grid.
    """
    model.eval()
    device = next(model.parameters()).device

    src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)          # [1, S]
    trg_input = torch.tensor([[sos_idx] + pred_ids[:-1]], dtype=torch.long, device=device)  # [1, T]

    src_mask = (src_tensor != pad_idx).unsqueeze(1).unsqueeze(2)                   # [1, 1, 1, S]
    T = trg_input.size(1)
    trg_mask = torch.tril(torch.ones((T, T), device=device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)

    _, cross_attn = model(src_tensor, trg_input, src_mask, trg_mask)               # [1, H, T, S]
    heads_attn = cross_attn.squeeze(0).detach().cpu().numpy()                      # [H, T, S]

    n_heads = heads_attn.shape[0]
    cols = min(4, n_heads)
    rows = math.ceil(n_heads / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.0 * rows), dpi=200)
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
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.tick_params(axis="y", rotation=0, labelsize=8)

    plt.suptitle("Transformer Multi-Head Cross-Attention Specialization", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"[Visualizer] Saved Multi-Head Attention Grid to {save_path}")
    plt.close()


# =====================================================================
# 6. PHASE 4 SANITY CHECK
# =====================================================================

if __name__ == "__main__":
    from torch.utils.data import DataLoader, Subset
    from dataset import NMTBatchCollator, build_dataloaders
    from decoding import translate_and_visualize
    from engine import NMTTrainer

    print("=" * 65)
    print("Phase 4 Sanity Check: Custom Transformer From Scratch")
    print("=" * 65)

    cfg = NMTConfig(
        model_type="transformer",
        tokenizer_type="bpe",
        d_model=256,
        n_heads=8,
        num_layers=3,
        d_ff=1024,
        batch_size=8,
        num_epochs=1,
        max_seq_len=35,
    )
    train_loader, val_loader, _, src_tok, trg_tok = build_dataloaders(cfg)

    model = Transformer(src_tok.vocab_size, trg_tok.vocab_size, cfg).to(cfg.device)

    tiny_train = DataLoader(
        Subset(train_loader.dataset, range(16)),
        batch_size=8,
        collate_fn=NMTBatchCollator(cfg.pad_idx),
    )
    tiny_val = DataLoader(
        Subset(val_loader.dataset, range(16)),
        batch_size=8,
        collate_fn=NMTBatchCollator(cfg.pad_idx),
    )

    trainer = NMTTrainer(model, cfg, src_tok, trg_tok)
    trainer.fit(tiny_train, tiny_val)

    # Test single-sentence Beam Search + 2D Heatmap
    heatmap_file = cfg.root_dir / "outputs" / "sanity_transformer_attn.png"
    test_sent = "When I was little, I thought my country was the best on the planet."
    pred_vi, attn_mat = translate_and_visualize(
        model=model,
        src_sentence=test_sent,
        src_tokenizer=src_tok,
        trg_tokenizer=trg_tok,
        cfg=cfg,
        decode_method="beam",
        beam_size=3,
        save_path=heatmap_file,
    )
    print(f"[Check] Transformer 2D Attention Matrix Shape: {attn_mat.shape}")

    # Test 8-Head Grid Plotter
    src_ids = src_tok.encode(test_sent, add_special_tokens=True)
    pred_ids = trg_tok.encode(pred_vi, add_special_tokens=True)[1:]  # exclude <sos>
    plot_multihead_attention(
        model=model,
        src_ids=src_ids,
        pred_ids=pred_ids,
        src_tokens=src_tok.ids_to_tokens(src_ids),
        trg_tokens=trg_tok.ids_to_tokens(pred_ids),
        save_path=cfg.root_dir / "outputs" / "sanity_transformer_multihead.png",
    )