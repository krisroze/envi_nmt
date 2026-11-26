# engine.py
from dataclasses import asdict
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import sacrebleu
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs import NMTConfig
from dataset import UnifiedTokenizer
from decoding import beam_search_decode, greedy_decode_batch
from models.base_model import BaseNMTModel

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import wandb
except ImportError:
    wandb = None


def build_exp_tag(cfg: NMTConfig) -> str:
    """Builds a unique, collision-free experiment tag including attention & ablation flags."""
    if cfg.model_type.lower() == "seq2seq_lstm":
        return f"{cfg.model_type}_{cfg.attn_type}_{cfg.tokenizer_type}"
    tag = f"{cfg.model_type}_{cfg.tokenizer_type}"
    if not cfg.use_pos_enc:
        tag += "_nopos"
    return tag


# =====================================================================
# 1. NOAM LEARNING RATE SCHEDULER (VASWANI ET AL., 2017)
# =====================================================================

class NoamScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Implements the Noam Learning Rate Schedule from 'Attention Is All You Need':
        lr = factor * (d_model ** -0.5) * min(step ** -0.5, step * warmup_steps ** -1.5)
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        d_model: int,
        warmup_steps: int = 4000,
        factor: float = 1.0,
        last_epoch: int = -1,
    ):
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self.factor = factor
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        step = max(1, self._step_count)
        scale = self.factor * (
            (self.d_model ** -0.5)
            * min(step ** -0.5, step * (self.warmup_steps ** -1.5))
        )
        return [scale for _ in self.base_lrs]


# =====================================================================
# 2. UNIFIED TRAINER & SACREBLEU EVALUATOR
# =====================================================================

class NMTTrainer:
    """
    Unified training and evaluation engine for both Seq2SeqLSTM and Transformer.
    Features:
      - Automatic Mixed Precision (FP16) via torch.amp
      - Label-smoothed Cross-Entropy for training, unsmoothed CE for exact Perplexity
      - Step-level Noam scheduling (Transformer) or Epoch-level scheduling (LSTM)
      - Corpus-level BLEU evaluation via sacrebleu (Greedy or Beam Search)
      - Automatic best-BLEU and resumable checkpointing
    """

    def __init__(
        self,
        model: BaseNMTModel,
        cfg: NMTConfig,
        src_tokenizer: UnifiedTokenizer,
        trg_tokenizer: UnifiedTokenizer,
        use_noam_scheduler: Optional[bool] = None,
        exp_tag: Optional[str] = None,
    ):
        self.cfg = cfg
        self.exp_tag = exp_tag or build_exp_tag(cfg)
        self.device = torch.device(cfg.device)
        self.model = model.to(self.device)
        self.src_tokenizer = src_tokenizer
        self.trg_tokenizer = trg_tokenizer
        self.num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        # Default to Noam scheduler for Transformer, standard AdamW + ReduceLROnPlateau for LSTM
        if use_noam_scheduler is None:
            self.use_noam = (cfg.model_type.lower() == "transformer")
        else:
            self.use_noam = use_noam_scheduler

        if self.use_noam:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=1.0,  # Base LR scaled directly by NoamScheduler
                betas=(0.9, 0.98),
                eps=1e-9,
                weight_decay=1e-4,
            )
            self.scheduler = NoamScheduler(
                self.optimizer,
                d_model=cfg.d_model,
                warmup_steps=cfg.warmup_steps,
                factor=1.0,
            )
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=cfg.learning_rate,
                weight_decay=1e-4,
            )
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=2
            )

        # Training criterion (with label smoothing)
        self.train_criterion = nn.CrossEntropyLoss(
            ignore_index=cfg.pad_idx,
            label_smoothing=cfg.label_smoothing,
        )
        # Evaluation criterion (unsmoothed so exp(loss) == exact mathematical Perplexity)
        self.eval_criterion = nn.CrossEntropyLoss(
            ignore_index=cfg.pad_idx,
            label_smoothing=0.0,
        )

        # Mixed Precision Scaler (PyTorch 2.x compatible)
        self.amp_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.use_amp = cfg.use_amp and (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler(self.amp_device, enabled=self.use_amp)

        self.history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "val_ppl": [],
            "val_bleu": [],
            "lr": [],
            "epoch_time_sec": [],
        }
        self.best_val_bleu: float = -1.0
        self.total_train_time_sec: float = 0.0

        # Experiment Tracking (TensorBoard & Weights & Biases)
        self.tb_writer = None
        if cfg.use_tensorboard:
            if SummaryWriter is not None:
                tb_dir = cfg.log_dir / self.exp_tag
                self.tb_writer = SummaryWriter(log_dir=str(tb_dir))
                print(f"[Logger] TensorBoard logging enabled -> {tb_dir}")
            else:
                print("[Logger] Warning: 'tensorboard' not installed; skipping TensorBoard logging.")

        self.wandb_run = None
        if cfg.use_wandb:
            if wandb is not None:
                wandb_cfg = {
                    k: str(v) if isinstance(v, Path) else v
                    for k, v in asdict(cfg).items()
                }
                wandb_cfg["num_params"] = self.num_params
                self.wandb_run = wandb.init(
                    project=cfg.wandb_project,
                    name=self.exp_tag,
                    config=wandb_cfg,
                    reinit=True,
                )
                print(f"[Logger] Weights & Biases enabled -> project='{cfg.wandb_project}', run='{self.exp_tag}'")
            else:
                print("[Logger] Warning: 'wandb' not installed; skipping W&B logging.")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if self.tb_writer is not None:
            for k, v in metrics.items():
                self.tb_writer.add_scalar(k, v, global_step=step)
            self.tb_writer.flush()
        if self.wandb_run is not None:
            payload = dict(metrics)
            if step is not None:
                payload["epoch"] = step
            self.wandb_run.log(payload)

    def close_loggers(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
            self.tb_writer = None
        if self.wandb_run is not None:
            self.wandb_run.finish()
            self.wandb_run = None

    def train_epoch(self, train_loader: DataLoader, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        num_batches = len(train_loader)

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{self.cfg.num_epochs:02d} [Train]",
            leave=False,
        )

        for batch in pbar:
            src = batch["src"].to(self.device, non_blocking=True)            # [B, src_len]
            trg_input = batch["trg_input"].to(self.device, non_blocking=True)# [B, trg_len - 1]
            trg_y = batch["trg_y"].to(self.device, non_blocking=True)        # [B, trg_len - 1]
            src_mask = batch["src_mask"].to(self.device, non_blocking=True)  # [B, 1, 1, src_len]
            trg_mask = batch["trg_mask"].to(self.device, non_blocking=True)  # [B, 1, trg_len-1, trg_len-1]

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
                # logits: [B, trg_len - 1, trg_vocab_size]
                logits, _ = self.model(src, trg_input, src_mask, trg_mask)
                vocab_size = logits.size(-1)
                loss = self.train_criterion(
                    logits.reshape(-1, vocab_size),
                    trg_y.reshape(-1),
                )

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.clip_grad_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()

            if self.use_noam:
                self.scheduler.step()

            total_loss += loss.item()
            cur_lr = self.optimizer.param_groups[0]["lr"]
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{cur_lr:.2e}")

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def evaluate_loss(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Computes unsmoothed Cross-Entropy Loss and exact Perplexity on val_loader.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = len(val_loader)

        for batch in val_loader:
            src = batch["src"].to(self.device, non_blocking=True)
            trg_input = batch["trg_input"].to(self.device, non_blocking=True)
            trg_y = batch["trg_y"].to(self.device, non_blocking=True)
            src_mask = batch["src_mask"].to(self.device, non_blocking=True)
            trg_mask = batch["trg_mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast(self.amp_device, enabled=self.use_amp):
                logits, _ = self.model(src, trg_input, src_mask, trg_mask)
                vocab_size = logits.size(-1)
                loss = self.eval_criterion(
                    logits.reshape(-1, vocab_size),
                    trg_y.reshape(-1),
                )
            total_loss += loss.item()

        avg_loss = total_loss / max(1, num_batches)
        ppl = math.exp(min(avg_loss, 100.0))
        return avg_loss, ppl

    @torch.no_grad()
    def evaluate_bleu(
        self,
        data_loader: DataLoader,
        decode_method: str = "greedy",
        beam_size: int = 4,
        max_len: Optional[int] = None,
    ) -> Tuple[float, List[str], List[str]]:
        """
        Generates full translations across data_loader, detokenizes subwords,
        and computes official corpus-level BLEU via sacrebleu.

        Returns:
            bleu_score: float (0.0 to 100.0 scale)
            hypotheses: List[str] of detokenized model predictions
            references: List[str] of ground-truth Vietnamese sentences
        """
        self.model.eval()
        max_gen_len = max_len or self.cfg.max_seq_len
        hypotheses: List[str] = []
        references: List[str] = []

        pbar = tqdm(
            data_loader,
            desc=f"Eval BLEU ({decode_method.capitalize()})",
            leave=False,
        )

        for batch in pbar:
            src = batch["src"].to(self.device, non_blocking=True)          # [B, src_len]
            src_mask = batch["src_mask"].to(self.device, non_blocking=True)# [B, 1, 1, src_len]
            trg_texts = batch["trg_texts"]

            if decode_method.lower() == "greedy":
                pred_id_lists = greedy_decode_batch(
                    self.model,
                    src,
                    src_mask,
                    max_len=max_gen_len,
                    sos_idx=self.cfg.sos_idx,
                    eos_idx=self.cfg.eos_idx,
                )
                for pred_ids in pred_id_lists:
                    hypotheses.append(
                        self.trg_tokenizer.decode(pred_ids, skip_special_tokens=True)
                    )
            elif decode_method.lower() == "beam":
                # Run Beam Search per sentence in the batch
                for i in range(src.size(0)):
                    src_single = src[i : i + 1]             # [1, src_len]
                    mask_single = src_mask[i : i + 1]       # [1, 1, 1, src_len]
                    pred_ids, _ = beam_search_decode(
                        self.model,
                        src_single,
                        mask_single,
                        beam_size=beam_size,
                        max_len=max_gen_len,
                        sos_idx=self.cfg.sos_idx,
                        eos_idx=self.cfg.eos_idx,
                    )
                    hypotheses.append(
                        self.trg_tokenizer.decode(pred_ids, skip_special_tokens=True)
                    )
            else:
                raise ValueError(f"Unknown decode_method: {decode_method}")

            references.extend(trg_texts)

        bleu = sacrebleu.corpus_bleu(hypotheses, [references])
        return bleu.score, hypotheses, references

    def save_checkpoint(self, filename: str, epoch: int, val_bleu: float) -> Path:
        path = self.cfg.checkpoint_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_bleu": self.best_val_bleu,
                "val_bleu": val_bleu,
                "history": self.history,
                "config": self.cfg,
            },
            path,
        )
        return path

    def load_checkpoint(self, path: Path) -> int:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.best_val_bleu = ckpt.get("best_val_bleu", -1.0)
        self.history = ckpt.get("history", self.history)
        print(
            f"[Trainer] Loaded checkpoint '{path.name}' "
            f"(Epoch {ckpt['epoch']}, Best BLEU: {self.best_val_bleu:.2f})"
        )
        return ckpt["epoch"]

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        tag = self.exp_tag
        print(
            f"\n[Trainer] Starting training for {tag.upper()} on {self.device} "
            f"(AMP={self.use_amp}, Params={self.num_params:,})"
        )

        for epoch in range(1, self.cfg.num_epochs + 1):
            t0 = time.time()
            train_loss = self.train_epoch(train_loader, epoch)
            val_loss, val_ppl = self.evaluate_loss(val_loader)
            val_bleu, hyps, refs = self.evaluate_bleu(val_loader, decode_method="greedy")

            if not self.use_noam:
                self.scheduler.step(val_bleu)

            elapsed = time.time() - t0
            cur_lr = self.optimizer.param_groups[0]["lr"]
            self.total_train_time_sec += elapsed

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_ppl"].append(val_ppl)
            self.history["val_bleu"].append(val_bleu)
            self.history["lr"].append(cur_lr)
            self.history["epoch_time_sec"].append(elapsed)

            self.log_metrics(
                {
                    "train/loss": train_loss,
                    "train/lr": cur_lr,
                    "train/epoch_time_sec": elapsed,
                    "val/loss": val_loss,
                    "val/ppl": val_ppl,
                    "val/bleu_greedy": val_bleu,
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch:02d}/{self.cfg.num_epochs:02d} ({elapsed:.1f}s) | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | Val BLEU: {val_bleu:.2f}"
            )
            # Show a live translation sample after every epoch
            if hyps and refs:
                print(f"   [Sample Ref] : {refs[0]}")
                print(f"   [Sample Pred]: {hyps[0]}")

            # Save latest and best checkpoints
            self.save_checkpoint(f"{tag}_last.pt", epoch, val_bleu)
            if val_bleu > self.best_val_bleu:
                self.best_val_bleu = val_bleu
                best_path = self.save_checkpoint(f"{tag}_best.pt", epoch, val_bleu)
                print(f"   --> New Best Val BLEU ({val_bleu:.2f}) saved to {best_path.name}")

        return self.history


# =====================================================================
# 3. PHASE 2 SANITY CHECK (MOCK MODEL END-TO-END TEST)
# =====================================================================

class _DummyNMTModel(BaseNMTModel):
    """
    Lightweight dummy model adhering to BaseNMTModel to verify that
    Trainer, Greedy Search, Beam Search, sacrebleu, and 2D Attention Heatmaps
    work together before we plug in Seq2SeqLSTM (Phase 3) and Transformer (Phase 4).
    """
    def __init__(self, src_vocab: int, trg_vocab: int, d_model: int = 64):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, d_model)
        self.trg_emb = nn.Embedding(trg_vocab, d_model)
        self.out_proj = nn.Linear(d_model, trg_vocab)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.src_emb(src)  # [B, src_len, d_model]

    def decode_step(
        self,
        prev_tokens: torch.Tensor,
        encoder_states: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # prev_tokens: [B, cur_len], encoder_states: [B, src_len, d_model]
        q = self.trg_emb(prev_tokens[:, -1:])                      # [B, 1, d_model]
        scores = torch.bmm(q, encoder_states.transpose(1, 2))      # [B, 1, src_len]
        mask_2d = src_mask.squeeze(1)                              # [B, 1, src_len]
        scores = scores.masked_fill(~mask_2d, -1e4)
        attn = torch.softmax(scores, dim=-1)                       # [B, 1, src_len]
        context = torch.bmm(attn, encoder_states)                  # [B, 1, d_model]
        logits = self.out_proj((q + context).squeeze(1))           # [B, trg_vocab]
        return logits, attn.squeeze(1), encoder_states

    def forward(
        self,
        src: torch.Tensor,
        trg_input: torch.Tensor,
        src_mask: torch.Tensor,
        trg_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.encode(src, src_mask)                           # [B, src_len, d_model]
        q = self.trg_emb(trg_input)                                # [B, trg_len, d_model]
        scores = torch.bmm(q, enc.transpose(1, 2))                 # [B, trg_len, src_len]
        scores = scores.masked_fill(~src_mask.squeeze(1), -1e4)
        attn = torch.softmax(scores, dim=-1)                       # [B, trg_len, src_len]
        context = torch.bmm(attn, enc)                             # [B, trg_len, d_model]
        logits = self.out_proj(q + context)                        # [B, trg_len, trg_vocab]
        return logits, attn


if __name__ == "__main__":
    from torch.utils.data import Subset
    from dataset import NMTBatchCollator, build_dataloaders
    from decoding import translate_and_visualize

    print("=" * 65)
    print("Phase 2 Sanity Check: Shared Engine, Decoding & Heatmap Plotter")
    print("=" * 65)

    cfg = NMTConfig(tokenizer_type="bpe", batch_size=8, num_epochs=1, max_seq_len=30)
    train_loader, val_loader, _, src_tok, trg_tok = build_dataloaders(cfg)

    # Create tiny 16-sentence subset loaders for a 2-second sanity check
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

    dummy_model = _DummyNMTModel(src_tok.vocab_size, trg_tok.vocab_size, d_model=64)
    trainer = NMTTrainer(dummy_model, cfg, src_tok, trg_tok)

    # 1. Test Training + Validation Loss/PPL + Greedy sacrebleu
    trainer.fit(tiny_train, tiny_val)

    # 2. Test Beam Search sacrebleu
    beam_bleu, _, _ = trainer.evaluate_bleu(tiny_val, decode_method="beam", beam_size=3)
    print(f"[Sanity Check] Beam Search (K=3) BLEU ran cleanly: {beam_bleu:.2f}")

    # 3. Test Single-Sentence Translation + 2D Attention Heatmap Saving
    heatmap_path = cfg.root_dir / "outputs" / "sanity_check_attention.png"
    pred_vi, attn = translate_and_visualize(
        model=dummy_model,
        src_sentence="When I was little, I thought my country was the best on the planet.",
        src_tokenizer=src_tok,
        trg_tokenizer=trg_tok,
        cfg=cfg,
        decode_method="beam",
        beam_size=3,
        save_path=heatmap_path,
    )
    print(f"[Sanity Check] Attention matrix shape: {attn.shape}")