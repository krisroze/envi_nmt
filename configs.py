# configs.py
from dataclasses import dataclass
from pathlib import Path
try:
    import torch
    _CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    _CUDA_AVAILABLE = False


@dataclass
class NMTConfig:
    # --- Project Paths ---
    root_dir: Path = Path(__file__).parent
    raw_data_dir: Path = None
    processed_data_dir: Path = None
    checkpoint_dir: Path = None

    # --- Shared Special Token Schema (Strictly Enforced) ---
    pad_token: str = "<pad>"
    sos_token: str = "<sos>"
    eos_token: str = "<eos>"
    unk_token: str = "<unk>"

    pad_idx: int = 0
    sos_idx: int = 1
    eos_idx: int = 2
    unk_idx: int = 3

    # --- Tokenizer & Data Settings ---
    tokenizer_type: str = "bpe"      # Options: "word", "bpe", "sentencepiece"
    src_vocab_size: int = 16000      # Compact vocab for fast single-GPU softmax
    trg_vocab_size: int = 16000
    min_freq: int = 2
    max_seq_len: int = 100           # Max subword length for training filter

    # --- Shared Model Hyperparameters (T4 / P100 GPU Optimized) ---
    model_type: str = "transformer"  # Options: "seq2seq_lstm", "transformer"
    d_model: int = 256               # Embedding & hidden dimension
    n_heads: int = 8                 # Transformer attention heads (256 / 8 = 32 d_k)
    num_layers: int = 3              # Encoder & Decoder layers
    d_ff: int = 1024                 # Transformer Feed-Forward dimension
    dropout: float = 0.1
    attn_type: str = "bahdanau"      # For LSTM: "bahdanau" or "luong"
    use_pos_enc: bool = True         # For Transformer ablation (with/without PositionalEncoding)

    # --- Experiment Tracking (TensorBoard / W&B) ---
    use_tensorboard: bool = True
    use_wandb: bool = False
    wandb_project: str = "envi-nmt-iwslt15"
    log_dir: Path = None

    # --- Training Hyperparameters ---
    batch_size: int = 64
    num_epochs: int = 15
    learning_rate: float = 5e-4      # Base LR for AdamW / LSTM
    warmup_steps: int = 4000         # For Transformer Noam Scheduler
    clip_grad_norm: float = 1.0
    label_smoothing: float = 0.1
    teacher_forcing_ratio: float = 0.5  # Used by Seq2Seq LSTM

    # --- Hardware ---
    device: str = "cuda" if _CUDA_AVAILABLE else "cpu"
    use_amp: bool = _CUDA_AVAILABLE  # Mixed precision (FP16)
    seed: int = 42

    def __post_init__(self):
        self.root_dir = Path(self.root_dir)
        self.raw_data_dir = (
            Path(self.raw_data_dir)
            if self.raw_data_dir is not None
            else (self.root_dir / "data" / "raw")
        )
        self.processed_data_dir = (
            Path(self.processed_data_dir)
            if self.processed_data_dir is not None
            else (self.root_dir / "data" / "processed")
        )
        self.checkpoint_dir = (
            Path(self.checkpoint_dir)
            if self.checkpoint_dir is not None
            else (self.root_dir / "checkpoints")
        )
        self.log_dir = (
            Path(self.log_dir)
            if self.log_dir is not None
            else (self.root_dir / "runs")
        )

        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)