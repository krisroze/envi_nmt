# train.py
import argparse
import json
import random
import time
import numpy as np
import torch

from configs import NMTConfig
from dataset import build_dataloaders
from decoding import translate_and_visualize
from engine import NMTTrainer, build_exp_tag
from models.seq2seq_lstm import Seq2SeqLSTM
from models.transformer import Transformer, plot_multihead_attention


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(cfg: NMTConfig, src_vocab: int, trg_vocab: int):
    if cfg.model_type.lower() == "seq2seq_lstm":
        return Seq2SeqLSTM(src_vocab, trg_vocab, cfg)
    elif cfg.model_type.lower() == "transformer":
        return Transformer(src_vocab, trg_vocab, cfg)
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")


def main():
    parser = argparse.ArgumentParser(description="Unified En-Vi NMT Trainer & Evaluator")
    parser.add_argument("--model_type", type=str, default="transformer", choices=["seq2seq_lstm", "transformer"])
    parser.add_argument("--attn_type", type=str, default="bahdanau", choices=["bahdanau", "luong"])
    parser.add_argument("--tokenizer_type", type=str, default="bpe", choices=["word", "bpe", "sentencepiece"])
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=3)
    parser.add_argument("--d_ff", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--teacher_forcing_ratio", type=float, default=1.0)
    parser.add_argument("--no_pos_enc", action="store_true", help="Disable PositionalEncoding in Transformer (ablation)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=4000)
    parser.add_argument("--beam_size", type=int, default=4)
    parser.add_argument("--exp_tag", type=str, default=None, help="Optional custom experiment tag for checkpoints/logs")
    parser.add_argument("--use_wandb", action="store_true", help="Log training curves to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="envi-nmt-iwslt15")
    parser.add_argument("--no_tensorboard", action="store_true", help="Disable TensorBoard logging")
    parser.add_argument("--eval_only", action="store_true", help="Skip training and evaluate best checkpoint")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()

    cfg = NMTConfig(
        model_type=args.model_type,
        attn_type=args.attn_type,
        tokenizer_type=args.tokenizer_type,
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        use_pos_enc=(not args.no_pos_enc),
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        teacher_forcing_ratio=args.teacher_forcing_ratio,
        use_tensorboard=(not args.no_tensorboard),
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
    )
    set_seed(cfg.seed)

    # 1. Build DataLoaders & Tokenizers
    train_loader, val_loader, test_loader, src_tok, trg_tok = build_dataloaders(cfg)

    # 2. Initialize Model & Trainer
    exp_tag = args.exp_tag or build_exp_tag(cfg)
    model = build_model(cfg, src_tok.vocab_size, trg_tok.vocab_size)
    trainer = NMTTrainer(model, cfg, src_tok, trg_tok, exp_tag=exp_tag)

    if args.resume:
        last_ckpt = cfg.checkpoint_dir / f"{exp_tag}_last.pt"
        if last_ckpt.exists():
            trainer.load_checkpoint(last_ckpt)

    # 3. Train Model
    if not args.eval_only:
        trainer.fit(train_loader, val_loader)

    # 4. Load Best Checkpoint for Official Test Set (tst2013) Evaluation
    best_ckpt = cfg.checkpoint_dir / f"{exp_tag}_best.pt"
    if best_ckpt.exists():
        trainer.load_checkpoint(best_ckpt)

    print(f"\nEvaluating {exp_tag.upper()} on Test Set (tst2013)...")
    test_loss, test_ppl = trainer.evaluate_loss(test_loader)

    t0 = time.time()
    greedy_bleu, greedy_hyps, refs = trainer.evaluate_bleu(test_loader, decode_method="greedy")
    greedy_time_sec = time.time() - t0

    t0 = time.time()
    beam_bleu, beam_hyps, _ = trainer.evaluate_bleu(
        test_loader, decode_method="beam", beam_size=args.beam_size
    )
    beam_time_sec = time.time() - t0

    trainer.log_metrics(
        {
            "test/loss": test_loss,
            "test/ppl": test_ppl,
            "test/bleu_greedy": greedy_bleu,
            "test/bleu_beam": beam_bleu,
            "test/greedy_time_sec": greedy_time_sec,
            "test/beam_time_sec": beam_time_sec,
        }
    )

    print("=" * 65)
    print(f"FINAL TEST RESULTS [{exp_tag.upper()}]")
    print(f"  Trainable Params:        {trainer.num_params:,}")
    print(f"  Test Loss:               {test_loss:.4f}")
    print(f"  Test Perplexity (PPL):   {test_ppl:.2f}")
    print(f"  Test BLEU (Greedy):      {greedy_bleu:.2f} ({greedy_time_sec:.1f}s)")
    print(f"  Test BLEU (Beam K={args.beam_size}):    {beam_bleu:.2f} ({beam_time_sec:.1f}s)")
    print("=" * 65)

    # 5. Generate & Save 2D Attention Alignment Heatmap on a Sample Sentence
    out_dir = cfg.root_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_en = "When I was little, I thought my country was the best on the planet."
    heatmap_path = out_dir / f"attn_{exp_tag}.png"
    pred_vi, _ = translate_and_visualize(
        model=model,
        src_sentence=sample_en,
        src_tokenizer=src_tok,
        trg_tokenizer=trg_tok,
        cfg=cfg,
        decode_method="beam",
        beam_size=args.beam_size,
        save_path=heatmap_path,
    )
    print(f"[Sample En]: {sample_en}")
    print(f"[Pred Vi]  : {pred_vi}")

    if isinstance(model, Transformer):
        src_ids = src_tok.encode(sample_en, add_special_tokens=True)
        pred_ids = trg_tok.encode(pred_vi, add_special_tokens=True)[1:]
        plot_multihead_attention(
            model=model,
            src_ids=src_ids,
            pred_ids=pred_ids,
            src_tokens=src_tok.ids_to_tokens(src_ids),
            trg_tokens=trg_tok.ids_to_tokens(pred_ids),
            save_path=out_dir / f"multihead_{exp_tag}.png",
        )

    # 6. Save Full Test Predictions for Quantitative Error Analysis
    test_src_lines = list(test_loader.dataset.src_lines)
    preds_path = out_dir / f"preds_{exp_tag}.json"
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": exp_tag,
                "beam_size": args.beam_size,
                "src": test_src_lines,
                "ref": refs,
                "greedy_pred": greedy_hyps,
                "beam_pred": beam_hyps,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[Done] Saved full tst2013 predictions to {preds_path}")

    # 7. Save JSON Metrics Summary for Report Tables
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    summary = {
        "experiment": exp_tag,
        "model_type": cfg.model_type,
        "attn_type": cfg.attn_type if cfg.model_type == "seq2seq_lstm" else None,
        "tokenizer_type": cfg.tokenizer_type,
        "num_params": trainer.num_params,
        "hardware": gpu_name,
        "hyperparams": {
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "num_layers": cfg.num_layers,
            "d_ff": cfg.d_ff,
            "dropout": cfg.dropout,
            "label_smoothing": cfg.label_smoothing,
            "use_pos_enc": cfg.use_pos_enc,
            "teacher_forcing_ratio": cfg.teacher_forcing_ratio,
            "batch_size": cfg.batch_size,
            "epochs": cfg.num_epochs,
            "beam_size": args.beam_size,
        },
        "total_train_time_sec": trainer.total_train_time_sec,
        "greedy_time_sec": greedy_time_sec,
        "beam_time_sec": beam_time_sec,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "test_bleu_greedy": greedy_bleu,
        "test_bleu_beam": beam_bleu,
        "sample_en": sample_en,
        "sample_pred_vi": pred_vi,
        "history": trainer.history,
    }
    summary_path = out_dir / f"metrics_{exp_tag}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved full metrics summary to {summary_path}")

    trainer.close_loggers()


if __name__ == "__main__":
    main()