# eda_iwslt15.py
import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from configs import NMTConfig
from dataset import (
    UnifiedTokenizer,
    _read_lines_exact,
    clean_text,
    download_iwslt15,
    prepare_parallel_corpus,
)

SPLITS: Tuple[str, ...] = ("train", "tst2012", "tst2013")
LANGS: Tuple[str, ...] = ("en", "vi")
TOKENIZER_TYPES: Tuple[str, ...] = ("word", "bpe", "sentencepiece")


def compute_lang_stats(lines: List[str]) -> Dict[str, Any]:
    """Computes whitespace-delimited sentence length and vocabulary statistics."""
    lengths = [len(line.split()) for line in lines]
    total_words = sum(lengths)
    unique_words = len({word for line in lines for word in line.split()})
    return {
        "num_lines": len(lines),
        "total_words": total_words,
        "avg_len": (total_words / len(lines)) if lines else 0.0,
        "max_len": max(lengths) if lengths else 0,
        "unique_words": unique_words,
    }


def verify_and_load_raw_splits(
    raw_data_dir: Path,
) -> Tuple[Dict[str, Dict[str, List[str]]], Dict[str, Any]]:
    """
    Verifies all 6 raw IWSLT'15 files exist, checks EN-VI line count balance per split,
    and inspects split provenance (flagging if single-eval fallback holdout was used).
    """
    missing = [
        f"{split}.{lang}"
        for split in SPLITS
        for lang in LANGS
        if not (raw_data_dir / f"{split}.{lang}").exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required IWSLT'15 raw files in {raw_data_dir}: {missing}"
        )

    raw_splits: Dict[str, Dict[str, List[str]]] = {}
    for split in SPLITS:
        en_path = raw_data_dir / f"{split}.en"
        vi_path = raw_data_dir / f"{split}.vi"
        en_lines = _read_lines_exact(en_path)
        vi_lines = _read_lines_exact(vi_path)
        if len(en_lines) != len(vi_lines):
            raise ValueError(
                f"Raw EN-VI line count mismatch in split '{split}': "
                f"{en_path.name}={len(en_lines)} vs {vi_path.name}={len(vi_lines)}"
            )
        raw_splits[split] = {"en": en_lines, "vi": vi_lines}

    prov_path = raw_data_dir / "split_provenance.json"
    if prov_path.exists():
        provenance = json.loads(prov_path.read_text(encoding="utf-8"))
    else:
        suspected_holdout = len(raw_splits["tst2012"]["en"]) == 1500
        provenance = {
            "source_mode": "pre_staged",
            "fallback_holdout_used": None,
            "fallback_holdout_suspected": suspected_holdout,
            "eval_splits_verified": False,
            "note": (
                "Pre-staged files without split_provenance.json; verify tst2012/tst2013 "
                "against official IWSLT'15 TED splits before publishing final benchmark tables."
            ),
        }

    return raw_splits, provenance


def compute_oov_stats(tokenizer: UnifiedTokenizer, lines: List[str]) -> Dict[str, Any]:
    """
    Encodes lines with add_special_tokens=False and counts <unk> token IDs.
    Outputs numerator (unk_count), denominator (total_tokens), rate, and percentage;
    uses None (JSON null) if total_tokens == 0.
    """
    unk_idx = tokenizer.cfg.unk_idx
    unk_count = 0
    total_tokens = 0

    for line in lines:
        ids = tokenizer.encode(line, add_special_tokens=False)
        total_tokens += len(ids)
        unk_count += sum(1 for tok_id in ids if tok_id == unk_idx)

    if total_tokens == 0:
        oov_rate: Optional[float] = None
        oov_pct: Optional[float] = None
    else:
        oov_rate = unk_count / total_tokens
        oov_pct = oov_rate * 100.0

    return {
        "vocab_size": tokenizer.vocab_size,
        "unk_idx": unk_idx,
        "unk_count": unk_count,
        "total_tokens": total_tokens,
        "oov_rate": oov_rate,
        "oov_pct": oov_pct,
    }


def collect_eda(
    cfg: NMTConfig,
    allow_download: bool = True,
    max_words: int = 100,
) -> Dict[str, Any]:
    """
    Collects split statistics (before/after cleaning & train filtering) and
    tst2013 OOV measurements across Word, BPE, and SentencePiece (Unigram) tokenizers.
    """
    if allow_download:
        download_iwslt15(cfg)

    raw_splits, provenance = verify_and_load_raw_splits(cfg.raw_data_dir)

    splits_report: Dict[str, Any] = {}
    cleaned_splits: Dict[str, Tuple[List[str], List[str]]] = {}

    for split in SPLITS:
        is_train = split == "train"
        raw_en = raw_splits[split]["en"]
        raw_vi = raw_splits[split]["vi"]

        filtered_empty = 0
        filtered_over_max_words = 0
        if is_train:
            for s_raw, t_raw in zip(raw_en, raw_vi):
                s_c = clean_text(s_raw)
                t_c = clean_text(t_raw)
                if not s_c or not t_c:
                    filtered_empty += 1
                elif len(s_c.split()) > max_words or len(t_c.split()) > max_words:
                    filtered_over_max_words += 1

        clean_en, clean_vi = prepare_parallel_corpus(
            cfg.raw_data_dir / f"{split}.en",
            cfg.raw_data_dir / f"{split}.vi",
            cfg.processed_data_dir / f"{split}.clean.en",
            cfg.processed_data_dir / f"{split}.clean.vi",
            is_train=is_train,
            max_words=max_words,
        )

        if not is_train and len(clean_en) != len(raw_en):
            raise ValueError(
                f"Evaluation split '{split}' changed pair count after cleaning: "
                f"before={len(raw_en)} vs after={len(clean_en)}"
            )

        cleaned_splits[split] = (clean_en, clean_vi)
        before_en_stats = compute_lang_stats(raw_en)
        before_vi_stats = compute_lang_stats(raw_vi)
        after_en_stats = compute_lang_stats(clean_en)
        after_vi_stats = compute_lang_stats(clean_vi)

        splits_report[split] = {
            "is_train": is_train,
            "num_pairs_before": len(raw_en),
            "num_pairs_after": len(clean_en),
            "num_pairs_filtered": len(raw_en) - len(clean_en),
            "filtered_empty": filtered_empty,
            "filtered_over_max_words": filtered_over_max_words,
            "before_clean": {
                "en": before_en_stats,
                "vi": before_vi_stats,
            },
            "after_clean": {
                "en": after_en_stats,
                "vi": after_vi_stats,
            },
            "en": after_en_stats,
            "vi": after_vi_stats,
        }

    train_clean_en_path = cfg.processed_data_dir / "train.clean.en"
    train_clean_vi_path = cfg.processed_data_dir / "train.clean.vi"
    test_clean_en, test_clean_vi = cleaned_splits["tst2013"]

    oov_report: Dict[str, Dict[str, Any]] = {}
    for tok_type in TOKENIZER_TYPES:
        tok_cfg = replace(cfg, tokenizer_type=tok_type)
        src_tok = UnifiedTokenizer(tok_cfg, lang="en")
        src_tok.train_or_load(train_clean_en_path, vocab_size=tok_cfg.src_vocab_size)

        trg_tok = UnifiedTokenizer(tok_cfg, lang="vi")
        trg_tok.train_or_load(train_clean_vi_path, vocab_size=tok_cfg.trg_vocab_size)

        oov_report[tok_type] = {
            "en": compute_oov_stats(src_tok, test_clean_en),
            "vi": compute_oov_stats(trg_tok, test_clean_vi),
        }

    return {
        "dataset": "IWSLT'15 English-Vietnamese",
        "config": {
            "src_vocab_size": cfg.src_vocab_size,
            "trg_vocab_size": cfg.trg_vocab_size,
            "min_freq": cfg.min_freq,
            "train_max_words": max_words,
            "oov_eval_split": "tst2013",
            "oov_add_special_tokens": False,
        },
        "provenance": provenance,
        "splits": splits_report,
        "oov_tst2013": oov_report,
    }


def format_eda_table(report: Dict[str, Any]) -> str:
    """Formats console tables directly from the JSON report dictionary."""
    lines: List[str] = []
    lines.append("=" * 105)
    lines.append("IWSLT'15 EN-VI EXPLORATORY DATA ANALYSIS (BEFORE & AFTER PIPELINE CLEANING)")
    lines.append("=" * 105)

    prov = report.get("provenance", {})
    lines.append(
        f"Provenance mode: {prov.get('source_mode', 'unknown')} | "
        f"Eval splits verified: {prov.get('eval_splits_verified', False)} | "
        f"Fallback holdout used: {prov.get('fallback_holdout_used')}"
    )
    if prov.get("fallback_holdout_used") or prov.get("fallback_holdout_suspected"):
        lines.append(
            "WARNING: Fallback 1,500-line holdout detected or suspected for tst2012. "
            "Verify official tst2012/tst2013 splits before publishing final benchmark tables."
        )

    lines.append("-" * 105)
    lines.append(
        f"{'Split':<9} | {'Pairs Raw':>10} | {'Pairs Clean':>11} | {'Filtered':>8} | "
        f"{'EN Avg/Max':>13} | {'EN Uniq (Raw->Cln)':>20} | "
        f"{'VI Avg/Max':>13} | {'VI Uniq (Raw->Cln)':>20}"
    )
    lines.append("-" * 105)

    for split in SPLITS:
        s = report["splits"][split]
        en_b, en_a = s["before_clean"]["en"], s["after_clean"]["en"]
        vi_b, vi_a = s["before_clean"]["vi"], s["after_clean"]["vi"]
        en_am = f"{en_a['avg_len']:.2f}/{en_a['max_len']}"
        vi_am = f"{vi_a['avg_len']:.2f}/{vi_a['max_len']}"
        en_u = f"{en_b['unique_words']}->{en_a['unique_words']}"
        vi_u = f"{vi_b['unique_words']}->{vi_a['unique_words']}"
        lines.append(
            f"{split:<9} | {s['num_pairs_before']:>10,} | {s['num_pairs_after']:>11,} | "
            f"{s['num_pairs_filtered']:>8,} | {en_am:>13} | {en_u:>20} | "
            f"{vi_am:>13} | {vi_u:>20}"
        )

    lines.append("\n" + "=" * 88)
    lines.append("OOV (<unk>) ANALYSIS ON TST2013 (add_special_tokens=False, trained on train only)")
    lines.append("=" * 88)
    lines.append(
        f"{'Tokenizer':<15} | {'Lang':<4} | {'Vocab':>8} | {'UNK IDs':>10} | "
        f"{'Total IDs':>11} | {'OOV Rate':>10} | {'OOV %':>9}"
    )
    lines.append("-" * 88)

    for tok_type in TOKENIZER_TYPES:
        for lang in LANGS:
            m = report["oov_tst2013"][tok_type][lang]
            rate_str = "null" if m["oov_rate"] is None else f"{m['oov_rate']:.6f}"
            pct_str = "null" if m["oov_pct"] is None else f"{m['oov_pct']:.2f}%"
            lines.append(
                f"{tok_type:<15} | {lang:<4} | {m['vocab_size']:>8,} | {m['unk_count']:>10,} | "
                f"{m['total_tokens']:>11,} | {rate_str:>10} | {pct_str:>9}"
            )
    lines.append("=" * 88)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="IWSLT'15 En-Vi EDA & Tokenizer OOV Analyzer")
    parser.add_argument("--root_dir", type=Path, default=None, help="Optional project root directory")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (default: outputs/eda_iwslt15.json)")
    parser.add_argument("--src_vocab_size", type=int, default=16000)
    parser.add_argument("--trg_vocab_size", type=int, default=16000)
    parser.add_argument("--min_freq", type=int, default=2)
    parser.add_argument("--max_words", type=int, default=100)
    parser.add_argument("--no_download", action="store_true", help="Require staged raw files without downloading")
    args = parser.parse_args(argv)

    cfg_kwargs: Dict[str, Any] = {
        "src_vocab_size": args.src_vocab_size,
        "trg_vocab_size": args.trg_vocab_size,
        "min_freq": args.min_freq,
        "use_tensorboard": False,
        "use_wandb": False,
    }
    if args.root_dir is not None:
        cfg_kwargs["root_dir"] = args.root_dir

    cfg = NMTConfig(**cfg_kwargs)
    out_path = args.out or (cfg.root_dir / "outputs" / "eda_iwslt15.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = collect_eda(cfg, allow_download=(not args.no_download), max_words=args.max_words)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(format_eda_table(report))
    print(f"[EDA] Saved structured report to {out_path}")
    return report


if __name__ == "__main__":
    main()

