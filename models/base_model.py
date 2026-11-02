# models/base_model.py
from abc import ABC, abstractmethod
from typing import Any, Tuple
import torch
import torch.nn as nn


class BaseNMTModel(nn.Module, ABC):
    """
    Standardized NMT interface so Trainer, Evaluator, Greedy/Beam Search,
    and 2D Attention Visualizer work identically across Seq2Seq LSTM and Transformer.
    """

    @abstractmethod
    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> Any:
        """
        Encodes the source sequence.
        Args:
            src:      # [batch_size, src_len]
            src_mask: # [batch_size, 1, 1, src_len]
        Returns:
            encoder_states (Tensor or Tuple of Tensors depending on architecture)
        """
        pass

    @abstractmethod
    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        encoder_states: Any,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """
        Executes a single decoding step (or causal prefix pass) for Greedy/Beam Search.
        Returns:
            step_logits:   # [batch_size, vocab_size] (logits for the next token)
            step_attn:     # [batch_size, src_len] (averaged cross-attention weights for current step)
            updated_state: # Updated hidden/cell state for LSTM (or encoder_states for Transformer)
        """
        pass

    @abstractmethod
    def forward(
        self,
        src: torch.Tensor,
        trg_input: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Full training forward pass.
        Args:
            src:       # [batch_size, src_len]
            trg_input: # [batch_size, trg_len]
            src_mask:  # [batch_size, 1, 1, src_len]
            trg_mask:  # [batch_size, 1, trg_len, trg_len]
        Returns:
            logits:            # [batch_size, trg_len, trg_vocab_size]
            attention_weights: # [batch_size, trg_len, src_len] (or [batch_size, n_heads, trg_len, src_len])
        """
        pass