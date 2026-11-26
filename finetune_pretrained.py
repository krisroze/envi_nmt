import argparse
import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import sacrebleu
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    PreTrainedTokenizerFast,
    get_linear_schedule_with_warmup,
)

from configs import NMTConfig
from dataset import download_iwslt15, prepare_parallel_corpus

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

try:
    import wandb
except ImportError:
    wandb = None


def load_envit5_tokenizer(model_name: str) -> PreTrainedTokenizerFast:
    """
    Bypasses the transformers v5.x T5Tokenizer.__init__ bug on Python 3.13
    by constructing PreTrainedTokenizerFast directly from tokenizer.json or spiece.model.
    """
    try:
        tok_file = hf_hub_download(repo_id=model_name, filename="tokenizer.json")
        tok_obj = Tokenizer.from_file(tok_file)
        return PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            pad_token="<pad>",
            eos_token="</s>",
            unk_token="<unk>",
        )
    except Exception:
        sp_file = hf_hub_download(repo_id=model_name, filename="spiece.model")
        sp = spm.SentencePieceProcessor()
        sp.Load(sp_file)
        vocab = [
            (sp.IdToPiece(i), float(sp.GetScore(i)))
            for i in range(sp.GetPieceSize())
        ]
        tok_obj = Tokenizer(models.Unigram(vocab, unk_id=sp.unk_id()))
        tok_obj.pre_tokenizer = pre_tokenizers.Metaspace()
        tok_obj.decoder = decoders.Metaspace()
        tok_obj.post_processor = processors.TemplateProcessing(
            single="$A </s>",
            special_tokens=[("</s>", sp.eos_id())],
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            pad_token="<pad>",
            eos_token="</s>",
            unk_token="<unk>",
        )


class EnViT5Dataset(Dataset):
    """Wraps cleaned IWSLT'15 parallel sentences with EnViT5 'en: ' and 'vi: ' prefixes."""

    def __init__(self, src_lines: List[str], trg_lines: List[str]):
        self.src_lines = [f"en: {s}" for s in src_lines]
        self.trg_lines = [f"vi: {t}" for t in trg_lines]

    def __len__(self) -> int:
        return len(self.src_lines)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.src_lines[idx], self.trg_lines[idx]


@torch.no_grad()
def evaluate_envit5_loss(
    model,
    tokenizer,
    src_lines: List[str],
    trg_lines: List[str],
    device: torch.device,
    batch_size: int = 32,
    max_len: int = 128,
) -> Tuple[float, float]:
    """Computes actual cross-entropy loss and perplexity on the evaluation split."""
    model.eval()
    eval_ds = EnViT5Dataset(src_lines, trg_lines)
    eval_loader = DataLoader(eval_ds, batch_size=batch_size, shuffle=False)
    total_loss = 0.0

    for src_batch, trg_batch in tqdm(eval_loader, desc="Eval EnViT5 Loss", leave=False):
        model_inputs = tokenizer(
            list(src_batch),
            max_length=max_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        model_inputs = {
            k: v.to(device) for k, v in model_inputs.items() if k in ("input_ids", "attention_mask")
        }
        labels = tokenizer(
            list(trg_batch),
            max_length=max_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        labels[labels == tokenizer.pad_token_id] = -100

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model(**model_inputs, labels=labels)
        total_loss += outputs.loss.item()

    avg_loss = total_loss / max(1, len(eval_loader))
    ppl = math.exp(min(avg_loss, 100.0))
    return avg_loss, ppl


@torch.no_grad()
def evaluate_envit5_bleu(
    model,
    tokenizer,
    src_lines: List[str],
    ref_lines: List[str],
    device: torch.device,
    batch_size: int = 32,
    num_beams: int = 1,
    max_len: int = 128,
) -> Tuple[float, List[str]]:
    model.eval()
    hypotheses: List[str] = []

    prefixed_src = [f"en: {s}" for s in src_lines]
    for i in tqdm(
        range(0, len(prefixed_src), batch_size),
        desc=f"Eval EnViT5 (beams={num_beams})",
        leave=False,
    ):
        batch_src = prefixed_src[i : i + batch_size]
        inputs = tokenizer(
            batch_src,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_len,
        )
        inputs = {k: v.to(device) for k, v in inputs.items() if k in ("input_ids", "attention_mask")}

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            outputs = model.generate(
                **inputs,
                max_length=max_len,
                num_beams=num_beams,
                early_stopping=(num_beams > 1),
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for d in decoded:
            clean_pred = d[3:].strip() if d.lower().startswith("vi:") else d.strip()
            hypotheses.append(clean_pred)

    bleu = sacrebleu.corpus_bleu(hypotheses, [ref_lines], force=True)
    return bleu.score, hypotheses


def main():
    parser = argparse.ArgumentParser(description="Phase 5: Pretrained EnViT5 Baseline")
    parser.add_argument("--model_name", type=str, default="VietAI/envit5-translation")
    parser.add_argument("--epochs", type=int, default=1, help="Number of fine-tuning epochs (0 for zero-shot)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_train_samples", type=int, default=30000)
    parser.add_argument("--exp_tag", type=str, default=None)
    parser.add_argument("--use_wandb", action="store_true", help="Log metrics to Weights & Biases")
    parser.add_argument("--wandb_project", type=str, default="envi-nmt-iwslt15")
    parser.add_argument("--no_tensorboard", action="store_true", help="Disable TensorBoard logging")
    args = parser.parse_args()

    cfg = NMTConfig()
    exp_tag = args.exp_tag or ("pretrained_envit5_zeroshot" if args.epochs == 0 else "pretrained_envit5")
    device = torch.device(cfg.device)
    download_iwslt15(cfg)

    train_src, train_trg = prepare_parallel_corpus(
        cfg.raw_data_dir / "train.en",
        cfg.raw_data_dir / "train.vi",
        cfg.processed_data_dir / "train.clean.en",
        cfg.processed_data_dir / "train.clean.vi",
        is_train=True,
    )
    test_src, test_trg = prepare_parallel_corpus(
        cfg.raw_data_dir / "tst2013.en",
        cfg.raw_data_dir / "tst2013.vi",
        cfg.processed_data_dir / "tst2013.clean.en",
        cfg.processed_data_dir / "tst2013.clean.vi",
        is_train=False,
    )

    print(f"[Pretrained] Loading {args.model_name} on {device}...")
    tokenizer = load_envit5_tokenizer(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name).to(device)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    tb_writer = None
    if not args.no_tensorboard and SummaryWriter is not None:
        tb_dir = cfg.log_dir / exp_tag
        tb_writer = SummaryWriter(log_dir=str(tb_dir))
        print(f"[Logger] TensorBoard logging enabled -> {tb_dir}")

    wandb_run = None
    if args.use_wandb and wandb is not None:
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=exp_tag,
            config={
                "model_name": args.model_name,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "grad_accum": args.grad_accum,
                "lr": args.lr,
                "max_train_samples": args.max_train_samples,
                "num_params": num_params,
            },
            reinit=True,
        )

    train_losses = []
    t_train_start = time.time()
    if args.epochs > 0:
        if args.max_train_samples and args.max_train_samples < len(train_src):
            train_src = train_src[: args.max_train_samples]
            train_trg = train_trg[: args.max_train_samples]

        train_ds = EnViT5Dataset(train_src, train_trg)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = (len(train_loader) // args.grad_accum) * args.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        for epoch in range(1, args.epochs + 1):
            model.train()
            epoch_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            pbar = tqdm(train_loader, desc=f"Fine-Tuning EnViT5 Epoch {epoch}/{args.epochs}")

            for step, (src_batch, trg_batch) in enumerate(pbar, 1):
                model_inputs = tokenizer(
                    list(src_batch),
                    max_length=128,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )
                model_inputs = {
                    k: v.to(device) for k, v in model_inputs.items() if k in ("input_ids", "attention_mask")
                }
                labels = tokenizer(
                    list(trg_batch),
                    max_length=128,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids.to(device)
                labels[labels == tokenizer.pad_token_id] = -100

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    outputs = model(**model_inputs, labels=labels)
                    loss = outputs.loss / args.grad_accum

                scaler.scale(loss).backward()
                epoch_loss += outputs.loss.item()

                if step % args.grad_accum == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                pbar.set_postfix(loss=f"{outputs.loss.item():.4f}")

            avg_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_loss)
            print(f"Epoch {epoch} Average Fine-Tuning Loss: {avg_loss:.4f}")
            if tb_writer is not None:
                tb_writer.add_scalar("train/loss", avg_loss, global_step=epoch)
            if wandb_run is not None:
                wandb_run.log({"train/loss": avg_loss, "epoch": epoch})

    total_train_time_sec = time.time() - t_train_start if args.epochs > 0 else 0.0

    print("\n[Pretrained] Evaluating on official tst2013 Test Split...")
    test_loss, test_ppl = evaluate_envit5_loss(
        model, tokenizer, test_src, test_trg, device, batch_size=32
    )
    t0 = time.time()
    greedy_bleu, greedy_hyps = evaluate_envit5_bleu(
        model, tokenizer, test_src, test_trg, device, batch_size=32, num_beams=1
    )
    greedy_time_sec = time.time() - t0

    t0 = time.time()
    beam_bleu, beam_hyps = evaluate_envit5_bleu(
        model, tokenizer, test_src, test_trg, device, batch_size=32, num_beams=4
    )
    beam_time_sec = time.time() - t0

    sample_en = "When I was little, I thought my country was the best on the planet."
    _, sample_hyps = evaluate_envit5_bleu(
        model, tokenizer, [sample_en], [""], device, batch_size=1, num_beams=4
    )
    pred_vi = sample_hyps[0]

    print("=" * 65)
    print(f"FINAL TEST RESULTS [{exp_tag.upper()}]")
    print(f"  Test Loss:            {test_loss:.4f}")
    print(f"  Test PPL:             {test_ppl:.2f}")
    print(f"  Test BLEU (Greedy):   {greedy_bleu:.2f} ({greedy_time_sec:.1f}s)")
    print(f"  Test BLEU (Beam K=4): {beam_bleu:.2f} ({beam_time_sec:.1f}s)")
    print(f"  Sample Pred Vi:       {pred_vi}")
    print("=" * 65)

    if tb_writer is not None:
        tb_writer.add_scalar("test/loss", test_loss)
        tb_writer.add_scalar("test/ppl", test_ppl)
        tb_writer.add_scalar("test/bleu_greedy", greedy_bleu)
        tb_writer.add_scalar("test/bleu_beam", beam_bleu)
        tb_writer.close()
    if wandb_run is not None:
        wandb_run.log(
            {
                "test/loss": test_loss,
                "test/ppl": test_ppl,
                "test/bleu_greedy": greedy_bleu,
                "test/bleu_beam": beam_bleu,
            }
        )
        wandb_run.finish()

    out_dir = cfg.root_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    preds_path = out_dir / f"preds_{exp_tag}.json"
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment": exp_tag,
                "beam_size": 4,
                "src": test_src,
                "ref": test_trg,
                "greedy_pred": greedy_hyps,
                "beam_pred": beam_hyps,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[Done] Saved full tst2013 predictions to {preds_path}")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    summary = {
        "experiment": exp_tag,
        "model_type": "pretrained_envit5",
        "tokenizer_type": "sentencepiece",
        "num_params": num_params,
        "hardware": gpu_name,
        "epochs": args.epochs,
        "total_train_time_sec": total_train_time_sec,
        "greedy_time_sec": greedy_time_sec,
        "beam_time_sec": beam_time_sec,
        "test_loss": test_loss,
        "test_ppl": test_ppl,
        "test_bleu_greedy": greedy_bleu,
        "test_bleu_beam": beam_bleu,
        "sample_en": sample_en,
        "sample_pred_vi": pred_vi,
        "history": {"train_loss": train_losses},
    }
    out_path = out_dir / f"metrics_{exp_tag}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Done] Saved Pretrained Baseline metrics to {out_path}")


if __name__ == "__main__":
    main()
