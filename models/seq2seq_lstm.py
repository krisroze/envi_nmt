# models/seq2seq_lstm.py
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from configs import NMTConfig
from models.base_model import BaseNMTModel


# =====================================================================
# 1. UNIFIED ATTENTION MODULE (BAHDANAU & LUONG)
# =====================================================================

class AttentionLayer(nn.Module):
    """
    Supports both:
      - 'bahdanau' (Additive Attention):   v_a^T * tanh(W_q * s_t + W_k * h_i)
      - 'luong'    (Multiplicative/General): s_t^T * W_a * h_i

    Operates seamlessly on both single-step queries [B, 1, D] (during decode_step)
    and multi-step queries [B, T, D] (during vectorized teacher-forced training).
    """

    def __init__(self, d_model: int, attn_type: str = "bahdanau"):
        super().__init__()
        self.d_model = d_model
        self.attn_type = attn_type.lower()

        if self.attn_type == "bahdanau":
            self.W_q = nn.Linear(d_model, d_model, bias=False)
            self.W_k = nn.Linear(d_model, d_model, bias=False)
            self.v_a = nn.Linear(d_model, 1, bias=False)
        elif self.attn_type == "luong":
            self.W_a = nn.Linear(d_model, d_model, bias=False)
        else:
            raise ValueError(f"Unsupported attn_type: {attn_type}. Choose 'bahdanau' or 'luong'.")

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query:    # [batch_size, trg_len, d_model] (Decoder hidden states)
            keys:     # [batch_size, src_len, d_model] (Encoder outputs)
            src_mask: # [batch_size, 1, 1, src_len]    (True for valid tokens, False for <pad>)
        Returns:
            context:      # [batch_size, trg_len, d_model]
            attn_weights: # [batch_size, trg_len, src_len]
        """
        if self.attn_type == "bahdanau":
            # q_proj: [B, T, 1, D], k_proj: [B, 1, S, D]
            q_proj = self.W_q(query).unsqueeze(2)
            k_proj = self.W_k(keys).unsqueeze(1)
            # energy: [B, T, S, D] -> scores: [B, T, S]
            scores = self.v_a(torch.tanh(q_proj + k_proj)).squeeze(-1)
        else:
            # Luong general attention: [B, T, D] x [B, D, S] -> [B, T, S]
            q_proj = self.W_a(query)
            scores = torch.bmm(q_proj, keys.transpose(1, 2))

        # Broadcast src_mask from [B, 1, 1, S] -> [B, 1, S] to match [B, T, S]
        mask_2d = src_mask.squeeze(1)  # [B, 1, S]
        # Use -1e4 so FP16 mixed-precision never overflows (min half is -65504)
        scores = scores.masked_fill(~mask_2d, -1e4)

        attn_weights = F.softmax(scores, dim=-1)          # [B, T, S]
        context = torch.bmm(attn_weights, keys)           # [B, T, D]

        return context, attn_weights


# =====================================================================
# 2. SEQ2SEQ BILSTM WITH ATTENTION (INHERITING BASENMTMODEL)
# =====================================================================

class Seq2SeqLSTM(BaseNMTModel):
    """
    Custom Seq2Seq BiLSTM with Bahdanau/Luong Attention from scratch.
    Exposes the exact same BaseNMTModel interface as Transformer:
      - encode(src, src_mask)
      - decode_step(prev_tokens, encoder_states, src_mask, trg_mask)
      - forward(src, trg_input, src_mask, trg_mask)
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
        self.num_layers = cfg.num_layers
        self.pad_idx = cfg.pad_idx
        self.teacher_forcing_ratio = cfg.teacher_forcing_ratio

        # --- Embeddings ---
        self.src_embedding = nn.Embedding(
            src_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx
        )
        self.trg_embedding = nn.Embedding(
            trg_vocab_size, cfg.d_model, padding_idx=cfg.pad_idx
        )
        self.dropout = nn.Dropout(cfg.dropout)

        # --- Bidirectional LSTM Encoder ---
        self.encoder_lstm = nn.LSTM(
            input_size=cfg.d_model,
            hidden_size=cfg.d_model,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        # Bridge bidirectional outputs [2 * d_model] -> [d_model]
        self.enc_out_bridge = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.init_h_bridge = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.init_c_bridge = nn.Linear(2 * cfg.d_model, cfg.d_model)

        # --- Unidirectional Multi-Layer LSTM Decoder ---
        self.decoder_lstm = nn.LSTM(
            input_size=cfg.d_model,
            hidden_size=cfg.d_model,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )

        # --- Attention & Output Projection ---
        self.attention = AttentionLayer(cfg.d_model, attn_type=cfg.attn_type)
        self.attn_combine = nn.Linear(2 * cfg.d_model, cfg.d_model)
        self.fc_out = nn.Linear(cfg.d_model, trg_vocab_size)

        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.constant_(param.data, 0.0)
                # Set forget gate bias to 1.0 to help long-range gradient flow
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)
            elif param.dim() > 1:
                nn.init.xavier_uniform_(param.data)

    def encode(
        self, src: torch.Tensor, src_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Encodes source sequence using a packed Bidirectional LSTM.

        Args:
            src:      # [batch_size, src_len]
            src_mask: # [batch_size, 1, 1, src_len]
        Returns:
            encoder_states: (encoder_outputs, (dec_hidden, dec_cell)) where
              - encoder_outputs: # [batch_size, src_len, d_model]
              - dec_hidden:      # [num_layers, batch_size, d_model]
              - dec_cell:        # [num_layers, batch_size, d_model]
        """
        batch_size, src_len = src.size()

        # 1. Embed source tokens: [B, src_len, d_model]
        embedded = self.dropout(self.src_embedding(src))

        # 2. Compute true unpadded lengths from src_mask: [B]
        src_lengths = src_mask.squeeze(1).squeeze(1).sum(dim=-1).to(torch.int64).cpu()
        src_lengths = torch.clamp(src_lengths, min=1)

        # 3. Pack padded sequence so backward LSTM ignores <pad>
        packed_emb = pack_padded_sequence(
            embedded, src_lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, (h_n, c_n) = self.encoder_lstm(packed_emb)

        # Unpack back to [B, src_len, 2 * d_model]
        enc_out_bi, _ = pad_packed_sequence(
            packed_out, batch_first=True, total_length=src_len
        )

        # Project bidirectional encoder outputs to [B, src_len, d_model]
        encoder_outputs = self.dropout(torch.tanh(self.enc_out_bridge(enc_out_bi)))

        # 4. Bridge final forward & backward states per layer for Decoder init:
        # h_n, c_n have shape [num_layers * 2, B, d_model]
        h_n = h_n.view(self.num_layers, 2, batch_size, self.d_model)
        c_n = c_n.view(self.num_layers, 2, batch_size, self.d_model)

        # Concatenate forward (0) and backward (1) along feature dim: [num_layers, B, 2 * d_model]
        h_cat = torch.cat([h_n[:, 0, :, :], h_n[:, 1, :, :]], dim=-1)
        c_cat = torch.cat([c_n[:, 0, :, :], c_n[:, 1, :, :]], dim=-1)

        dec_hidden = torch.tanh(self.init_h_bridge(h_cat))  # [num_layers, B, d_model]
        dec_cell = self.init_c_bridge(c_cat)                # [num_layers, B, d_model]

        return encoder_outputs, (dec_hidden, dec_cell)

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        encoder_states: Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        src_mask: torch.Tensor,
        trg_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Executes a single decoding step for Greedy Search, Beam Search, or
        scheduled-sampling training.

        Args:
            prev_tokens:    # [batch_size, cur_len] (takes only the latest token [:, -1:])
            encoder_states: (encoder_outputs, (hidden, cell))
            src_mask:       # [batch_size, 1, 1, src_len]
        Returns:
            step_logits:    # [batch_size, trg_vocab_size]
            step_attn:      # [batch_size, src_len]
            updated_states: (encoder_outputs, (new_hidden, new_cell))
        """
        encoder_outputs, (hidden, cell) = encoder_states

        # 1. Extract latest generated token: [B, 1] -> embed to [B, 1, d_model]
        latest_token = prev_tokens[:, -1:]
        emb = self.dropout(self.trg_embedding(latest_token))

        # 2. Step Decoder LSTM:
        # dec_out: [B, 1, d_model], new_hidden/new_cell: [num_layers, B, d_model]
        dec_out, (new_hidden, new_cell) = self.decoder_lstm(emb, (hidden, cell))

        # 3. Compute Attention over encoder_outputs using dec_out:
        # context: [B, 1, d_model], attn_weights: [B, 1, src_len]
        context, attn_weights = self.attention(dec_out, encoder_outputs, src_mask)

        # 4. Combine decoder state and context vector: [B, 1, 2 * d_model] -> [B, 1, d_model]
        combined = torch.cat([dec_out, context], dim=-1)
        attn_hidden = self.dropout(torch.tanh(self.attn_combine(combined)))

        # 5. Project to target vocabulary: [B, trg_vocab_size]
        step_logits = self.fc_out(attn_hidden.squeeze(1))
        step_attn = attn_weights.squeeze(1)  # [B, src_len]

        updated_states = (encoder_outputs, (new_hidden, new_cell))
        return step_logits, step_attn, updated_states

    def forward(
        self,
        src: torch.Tensor,
        trg_input: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full forward pass.
          - Uses fused vectorized cuDNN execution when teacher forcing is active
            (or during validation), running all T steps in parallel.
          - Uses step-by-step decoding when scheduled sampling triggers during training.

        Args:
            src:       # [batch_size, src_len]
            trg_input: # [batch_size, trg_len]
            src_mask:  # [batch_size, 1, 1, src_len]
            trg_mask:  # [batch_size, 1, trg_len, trg_len] (unused by unidirectional LSTM)
        Returns:
            logits:       # [batch_size, trg_len, trg_vocab_size]
            attn_weights: # [batch_size, trg_len, src_len]
        """
        encoder_states = self.encode(src, src_mask)
        encoder_outputs, (hidden, cell) = encoder_states
        trg_len = trg_input.size(1)

        # Decide whether to use fused teacher-forcing or step-by-step scheduled sampling
        use_all_teacher_forcing = (
            (not self.training) or (self.teacher_forcing_ratio >= 1.0)
        )

        if use_all_teacher_forcing:
            # --- FAST PATH: Vectorized across all trg_len steps ---
            emb = self.dropout(self.trg_embedding(trg_input))         # [B, T, D]
            dec_out, _ = self.decoder_lstm(emb, (hidden, cell))       # [B, T, D]
            context, attn_weights = self.attention(
                dec_out, encoder_outputs, src_mask
            )                                                         # [B, T, D], [B, T, S]
            combined = torch.cat([dec_out, context], dim=-1)          # [B, T, 2*D]
            attn_hidden = self.dropout(torch.tanh(self.attn_combine(combined)))
            logits = self.fc_out(attn_hidden)                         # [B, T, V]
            return logits, attn_weights

        # --- SCHEDULED SAMPLING PATH: Step-by-step autoregressive loop ---
        logits_list = []
        attn_list = []

        # Step 0 always receives <sos> (trg_input[:, 0:1])
        cur_input = trg_input[:, 0:1]  # [B, 1]

        for t in range(trg_len):
            step_logits, step_attn, encoder_states = self.decode_step(
                prev_tokens=cur_input,
                encoder_states=encoder_states,
                src_mask=src_mask,
            )
            logits_list.append(step_logits.unsqueeze(1))  # [B, 1, V]
            attn_list.append(step_attn.unsqueeze(1))      # [B, 1, S]

            if t + 1 < trg_len:
                use_tf = random.random() < self.teacher_forcing_ratio
                if use_tf:
                    cur_input = trg_input[:, t + 1 : t + 2]
                else:
                    cur_input = step_logits.argmax(dim=-1, keepdim=True).detach()

        logits = torch.cat(logits_list, dim=1)       # [B, T, V]
        attn_weights = torch.cat(attn_list, dim=1)   # [B, T, S]
        return logits, attn_weights


# =====================================================================
# 3. PHASE 3 SANITY CHECK (BAHDANAU & LUONG + ENGINE VERIFICATION)
# =====================================================================

if __name__ == "__main__":
    from torch.utils.data import DataLoader, Subset
    from dataset import NMTBatchCollator, build_dataloaders
    from decoding import translate_and_visualize
    from engine import NMTTrainer

    print("=" * 65)
    print("Phase 3 Sanity Check: Seq2Seq BiLSTM (Bahdanau & Luong Attention)")
    print("=" * 65)

    for attn_mode in ["bahdanau", "luong"]:
        print(f"\n--- Testing Seq2SeqLSTM with {attn_mode.upper()} Attention ---")
        cfg = NMTConfig(
            model_type="seq2seq_lstm",
            attn_type=attn_mode,
            tokenizer_type="bpe",
            batch_size=8,
            num_epochs=1,
            max_seq_len=35,
            teacher_forcing_ratio=0.5,
        )
        train_loader, val_loader, _, src_tok, trg_tok = build_dataloaders(cfg)

        model = Seq2SeqLSTM(src_tok.vocab_size, trg_tok.vocab_size, cfg).to(cfg.device)

        # 1. Verify mathematical equivalence between Fused Fast-Path and Step-by-Step Path
        model.eval()
        sample_batch = next(iter(val_loader))
        src = sample_batch["src"].to(cfg.device)
        trg_in = sample_batch["trg_input"].to(cfg.device)
        src_mask = sample_batch["src_mask"].to(cfg.device)

        with torch.no_grad():
            # Fused path
            logits_fused, attn_fused = model(src, trg_in, src_mask)
            # Step-by-step path via decode_step
            enc_states = model.encode(src, src_mask)
            step_logits_list = []
            for t in range(trg_in.size(1)):
                s_logits, _, enc_states = model.decode_step(
                    trg_in[:, : t + 1], enc_states, src_mask
                )
                step_logits_list.append(s_logits.unsqueeze(1))
            logits_step = torch.cat(step_logits_list, dim=1)

        max_diff = (logits_fused - logits_step).abs().max().item()
        print(f"[Check] Max diff between Fused & Step-by-Step paths: {max_diff:.2e}")
        assert max_diff < 1e-4, "Mismatch between Fused and Step-by-Step LSTM paths!"

        # 2. Run 1-epoch mini training + Beam Search + Heatmap check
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

        heatmap_file = cfg.root_dir / "outputs" / f"sanity_lstm_{attn_mode}.png"
        pred_vi, attn_mat = translate_and_visualize(
            model=model,
            src_sentence="When I was little, I thought my country was the best on the planet.",
            src_tokenizer=src_tok,
            trg_tokenizer=trg_tok,
            cfg=cfg,
            decode_method="beam",
            beam_size=3,
            save_path=heatmap_file,
        )
        print(f"[Check] {attn_mode.upper()} Attention Matrix Shape: {attn_mat.shape}")