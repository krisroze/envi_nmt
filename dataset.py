# dataset.py
import html
import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from configs import NMTConfig


# =====================================================================
# 1. DOWNLOAD & PREPROCESSING PIPELINE
# =====================================================================

def _find_split_file(all_files: List[Path], split_aliases: List[str], lang: str) -> Path:
    """
    Flexibly matches IWSLT'15 files regardless of whether they are named:
      - 'train.en', 'train.en.txt', 'train_en.txt'
      - 'IWSLT15.TED.tst2012.en-vi.en', 'tst2012.en.txt', etc.
    """
    for alias in split_aliases:
        # 1. Check direct filename matches (with or without .txt)
        for p in all_files:
            name_low = p.name.lower()
            if name_low in (
                f"{alias}.{lang}",
                f"{alias}.{lang}.txt",
                f"{alias}_{lang}.txt",
                f"{alias}-{lang}.txt",
            ):
                return p

        # 2. Check substring/extension matches (e.g. IWSLT15.TED.tst2012.en-vi.en)
        for p in all_files:
            name_low = p.name.lower()
            if alias in name_low and (
                name_low.endswith(f".{lang}")
                or name_low.endswith(f".{lang}.txt")
                or f".{lang}." in name_low
            ):
                return p
    return None


def download_iwslt15(cfg: NMTConfig) -> Path:
    """
    Ensures IWSLT'15 En-Vi files exist in cfg.raw_data_dir as:
    train.en, train.vi, tst2012.en, tst2012.vi, tst2013.en, tst2013.vi
    """
    required_files = [
        "train.en", "train.vi",
        "tst2012.en", "tst2012.vi",
        "tst2013.en", "tst2013.vi",
    ]
    if all((cfg.raw_data_dir / f).exists() for f in required_files):
        print(f"[Data] Found staged IWSLT'15 files in {cfg.raw_data_dir}")
        return cfg.raw_data_dir

    kaggle_input = Path("/kaggle/input/iwslt15-englishvietnamese")
    if not kaggle_input.exists():
        print("[Data] Resolving IWSLT'15 En-Vi via kagglehub cache...")
        import kagglehub
        downloaded_path = Path(
            kagglehub.dataset_download("tuannguyenvananh/iwslt15-englishvietnamese")
        )
    else:
        downloaded_path = kaggle_input

    all_files = [p for p in downloaded_path.rglob("*") if p.is_file()]
    print(f"[Data] Discovered files in archive: {[p.name for p in all_files]}")

    split_map = {
        "train": ["train"],
        "tst2012": ["tst2012", "val", "valid", "dev"],
        "tst2013": ["tst2013", "test", "tst"],
    }

    resolved: Dict[str, Path] = {}
    for split, aliases in split_map.items():
        for lang in ["en", "vi"]:
            key = f"{split}.{lang}"
            match = _find_split_file(all_files, aliases, lang)
            if match is not None:
                resolved[key] = match

    # Ensure train split exists
    if "train.en" not in resolved or "train.vi" not in resolved:
        raise FileNotFoundError(
            f"Could not identify train.en / train.vi among: {[p.name for p in all_files]}"
        )

    # Copy train files
    shutil.copy(resolved["train.en"], cfg.raw_data_dir / "train.en")
    shutil.copy(resolved["train.vi"], cfg.raw_data_dir / "train.vi")

    # Handle tst2012 (val) and tst2013 (test):
    # If the archive has both, copy both. If it only has one (e.g. tst2012 or tst2013),
    # use that file as tst2013 (test) and carve out 1,500 lines from train as tst2012 (val).
    has_2012 = "tst2012.en" in resolved and "tst2012.vi" in resolved
    has_2013 = "tst2013.en" in resolved and "tst2013.vi" in resolved

    if has_2012 and has_2013:
        shutil.copy(resolved["tst2012.en"], cfg.raw_data_dir / "tst2012.en")
        shutil.copy(resolved["tst2012.vi"], cfg.raw_data_dir / "tst2012.vi")
        shutil.copy(resolved["tst2013.en"], cfg.raw_data_dir / "tst2013.en")
        shutil.copy(resolved["tst2013.vi"], cfg.raw_data_dir / "tst2013.vi")
        provenance = {
            "source_mode": "archive_full_splits",
            "fallback_holdout_used": False,
            "eval_splits_verified": True,
            "resolved_files": {k: str(v.name) for k, v in resolved.items()},
        }
    elif has_2012 or has_2013:
        test_en_src = resolved["tst2013.en"] if has_2013 else resolved["tst2012.en"]
        test_vi_src = resolved["tst2013.vi"] if has_2013 else resolved["tst2012.vi"]
        shutil.copy(test_en_src, cfg.raw_data_dir / "tst2013.en")
        shutil.copy(test_vi_src, cfg.raw_data_dir / "tst2013.vi")

        print("[Data] Only one eval split found in archive. Holding out 1,500 pairs from train for validation (tst2012)...")
        with open(cfg.raw_data_dir / "train.en", "r", encoding="utf-8") as f_en, \
             open(cfg.raw_data_dir / "train.vi", "r", encoding="utf-8") as f_vi:
            en_lines = f_en.readlines()
            vi_lines = f_vi.readlines()

        if len(en_lines) != len(vi_lines):
            raise ValueError(
                f"Line count mismatch in split 'train' before holdout: "
                f"train.en={len(en_lines)} vs train.vi={len(vi_lines)}"
            )

        val_size = 1500
        with open(cfg.raw_data_dir / "train.en", "w", encoding="utf-8") as f_en, \
             open(cfg.raw_data_dir / "train.vi", "w", encoding="utf-8") as f_vi:
            f_en.writelines(en_lines[:-val_size])
            f_vi.writelines(vi_lines[:-val_size])

        with open(cfg.raw_data_dir / "tst2012.en", "w", encoding="utf-8") as f_en, \
             open(cfg.raw_data_dir / "tst2012.vi", "w", encoding="utf-8") as f_vi:
            f_en.writelines(en_lines[-val_size:])
            f_vi.writelines(vi_lines[-val_size:])

        provenance = {
            "source_mode": "archive_single_eval_fallback",
            "fallback_holdout_used": True,
            "eval_splits_verified": False,
            "holdout_val_size": val_size,
            "resolved_files": {k: str(v.name) for k, v in resolved.items()},
        }
    else:
        raise FileNotFoundError(
            f"Could not find validation/test splits among: {[p.name for p in all_files]}"
        )

    provenance_path = cfg.raw_data_dir / "split_provenance.json"
    with open(provenance_path, "w", encoding="utf-8") as f_prov:
        json.dump(provenance, f_prov, indent=2, ensure_ascii=False)

    print(f"[Data] Successfully staged all 6 IWSLT'15 files into {cfg.raw_data_dir}")
    return cfg.raw_data_dir


def _read_lines_exact(path: Path) -> List[str]:
    """Reads text lines splitting strictly on CR/LF without Unicode separator surprises."""
    with open(path, "r", encoding="utf-8") as f:
        return [line.rstrip("\r\n") for line in f]


def _infer_split_name(src_path: Path) -> str:
    name = src_path.name
    for suffix in (".clean.en", ".clean.vi", ".en.txt", ".vi.txt", ".en", ".vi"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return src_path.stem


def clean_text(text: str) -> str:
    """
    Cleans raw IWSLT'15 text:
    1. Unescapes HTML entities (&apos; -> ', &quot; -> ", etc.)
    2. Normalizes Unicode to NFC (critical for Vietnamese tone marks)
    3. Collapses redundant whitespace
    """
    text = html.unescape(text.strip())
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text


def prepare_parallel_corpus(
    src_raw_path: Path,
    trg_raw_path: Path,
    src_out_path: Path,
    trg_out_path: Path,
    is_train: bool = True,
    max_words: int = 100,
) -> Tuple[List[str], List[str]]:
    """
    Reads, cleans, and optionally length-filters parallel En-Vi files.
    Note: We NEVER filter validation/test splits so sacrebleu evaluation
    matches standard benchmark line counts.
    """
    split_name = _infer_split_name(src_raw_path)

    if src_raw_path.exists() and trg_raw_path.exists():
        raw_src_lines = _read_lines_exact(src_raw_path)
        raw_trg_lines = _read_lines_exact(trg_raw_path)
        if len(raw_src_lines) != len(raw_trg_lines):
            raise ValueError(
                f"Line count mismatch in split '{split_name}': "
                f"{src_raw_path.name} has {len(raw_src_lines)} lines vs "
                f"{trg_raw_path.name} has {len(raw_trg_lines)} lines."
            )
    else:
        raw_src_lines, raw_trg_lines = None, None

    if src_out_path.exists() and trg_out_path.exists():
        src_lines = _read_lines_exact(src_out_path)
        trg_lines = _read_lines_exact(trg_out_path)
        if len(src_lines) != len(trg_lines):
            raise ValueError(
                f"Cached line count mismatch in split '{split_name}': "
                f"{src_out_path.name} has {len(src_lines)} lines vs "
                f"{trg_out_path.name} has {len(trg_lines)} lines."
            )
        return src_lines, trg_lines

    if raw_src_lines is None or raw_trg_lines is None:
        raw_src_lines = _read_lines_exact(src_raw_path)
        raw_trg_lines = _read_lines_exact(trg_raw_path)
        if len(raw_src_lines) != len(raw_trg_lines):
            raise ValueError(
                f"Line count mismatch in split '{split_name}': "
                f"{src_raw_path.name} has {len(raw_src_lines)} lines vs "
                f"{trg_raw_path.name} has {len(raw_trg_lines)} lines."
            )

    src_clean, trg_clean = [], []
    for s_line, t_line in zip(raw_src_lines, raw_trg_lines):
        s = clean_text(s_line)
        t = clean_text(t_line)

        if is_train:
            # Skip empty lines or extreme length outliers during training
            if not s or not t:
                continue
            if len(s.split()) > max_words or len(t.split()) > max_words:
                continue

        src_clean.append(s)
        trg_clean.append(t)

    src_out_path.parent.mkdir(parents=True, exist_ok=True)
    trg_out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(src_out_path, "w", encoding="utf-8") as f_src, \
         open(trg_out_path, "w", encoding="utf-8") as f_trg:
        f_src.write(("\n".join(src_clean) + "\n") if src_clean else "")
        f_trg.write(("\n".join(trg_clean) + "\n") if trg_clean else "")

    print(f"[Data] Saved {len(src_clean):,} cleaned pairs to {src_out_path.name} / {trg_out_path.name}")
    return src_clean, trg_clean


# =====================================================================
# 2. UNIFIED TOKENIZER (Word-level, BPE, SentencePiece-Unigram)
# =====================================================================

class UnifiedTokenizer:
    """
    A single unified tokenizer wrapper supporting:
      - 'word': Word-level with punctuation splitting
      - 'bpe': Byte-Pair Encoding with Metaspace ('▁') preservation
      - 'sentencepiece': Unigram Language Model with Metaspace ('▁') (SentencePiece algorithm)

    Guarantees fixed special token IDs:
      <pad>: 0, <sos>: 1, <eos>: 2, <unk>: 3
    """

    def __init__(self, cfg: NMTConfig, lang: str):
        self.cfg = cfg
        self.lang = lang
        self.tok_type = cfg.tokenizer_type.lower()
        self.special_tokens = [
            cfg.pad_token,  # ID 0
            cfg.sos_token,  # ID 1
            cfg.eos_token,  # ID 2
            cfg.unk_token,  # ID 3
        ]
        self.save_path = (
            cfg.processed_data_dir / f"tokenizer_{self.tok_type}_{self.lang}.json"
        )
        self.tokenizer: Tokenizer = None

    def train_or_load(self, corpus_path: Path, vocab_size: int) -> None:
        if self.save_path.exists():
            self.tokenizer = Tokenizer.from_file(str(self.save_path))
            print(f"[Tokenizer] Loaded {self.tok_type.upper()} ({self.lang}) from {self.save_path.name} "
                  f"| Vocab size: {self.vocab_size}")
            return

        print(f"[Tokenizer] Training {self.tok_type.upper()} tokenizer for '{self.lang}'...")

        if self.tok_type == "word":
            self.tokenizer = Tokenizer(models.WordLevel(unk_token=self.cfg.unk_token))
            # Split on whitespace and isolate punctuation so "hello," != "hello"
            self.tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.WhitespaceSplit(),
                pre_tokenizers.Punctuation()
            ])
            trainer = trainers.WordLevelTrainer(
                vocab_size=vocab_size,
                min_frequency=self.cfg.min_freq,
                special_tokens=self.special_tokens,
            )

        elif self.tok_type == "bpe":
            self.tokenizer = Tokenizer(models.BPE(unk_token=self.cfg.unk_token))
            # Metaspace ('▁') preserves UTF-8 Vietnamese characters for heatmaps
            self.tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
            self.tokenizer.decoder = decoders.Metaspace()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=self.cfg.min_freq,
                special_tokens=self.special_tokens,
            )

        elif self.tok_type == "sentencepiece":
            self.tokenizer = Tokenizer(models.Unigram())
            self.tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
            self.tokenizer.decoder = decoders.Metaspace()
            trainer = trainers.UnigramTrainer(
                vocab_size=vocab_size,
                special_tokens=self.special_tokens,
                unk_token=self.cfg.unk_token,
            )
        else:
            raise ValueError(f"Unsupported tokenizer_type: {self.tok_type}")

        self.tokenizer.train(files=[str(corpus_path)], trainer=trainer)

        # Configure automatic <sos> and <eos> wrapping
        self.tokenizer.post_processor = processors.TemplateProcessing(
            single=f"{self.cfg.sos_token} $A {self.cfg.eos_token}",
            special_tokens=[
                (self.cfg.sos_token, self.cfg.sos_idx),
                (self.cfg.eos_token, self.cfg.eos_idx),
            ],
        )

        # Verify strict special token index contract
        assert self.tokenizer.token_to_id(self.cfg.pad_token) == self.cfg.pad_idx
        assert self.tokenizer.token_to_id(self.cfg.sos_token) == self.cfg.sos_idx
        assert self.tokenizer.token_to_id(self.cfg.eos_token) == self.cfg.eos_idx
        assert self.tokenizer.token_to_id(self.cfg.unk_token) == self.cfg.unk_idx

        self.tokenizer.save(str(self.save_path))
        print(f"[Tokenizer] Saved {self.save_path.name} | Vocab size: {self.vocab_size}")

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        """Converts raw string into list of token IDs."""
        text = clean_text(text)
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Detokenizes a list of token IDs back into a clean natural language string.
        Ready for direct evaluation with sacrebleu.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        # Truncate at <eos> if present during inference decoding
        if skip_special_tokens and self.cfg.eos_idx in ids:
            ids = ids[:ids.index(self.cfg.eos_idx)]

        if self.tok_type == "word":
            tokens = [
                self.tokenizer.id_to_token(i)
                for i in ids
                if not (skip_special_tokens and i in (self.cfg.pad_idx, self.cfg.sos_idx, self.cfg.eos_idx))
            ]
            text = " ".join(t for t in tokens if t is not None)
            # Clean up spaces before common punctuation for word-level
            text = re.sub(r"\s+([.,!?;:])", r"\1", text)
            return text.strip()
        else:
            return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens).strip()

    def ids_to_tokens(self, ids: List[int]) -> List[str]:
        """
        Converts token IDs into human-readable subword strings (e.g., ['<sos>', '▁tôi', '▁học', '<eos>'])
        for 2D Source-to-Target Attention Heatmap axis labels.
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return [self.tokenizer.id_to_token(i) for i in ids]


# =====================================================================
# 3. PYTORCH DATASET, MASKS & DATALOADER
# =====================================================================

def create_masks(
    src: torch.Tensor,
    trg_input: torch.Tensor,
    pad_idx: int = 0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constructs standardized boolean attention masks compatible with BOTH
    Transformer and Seq2Seq LSTM Attention.

    Args:
        src:       # [batch_size, src_len]
        trg_input: # [batch_size, trg_len] (typically trg[:, :-1])
        pad_idx:   # int (0)

    Returns:
        src_mask:  # [batch_size, 1, 1, src_len]
                   (True for valid tokens, False for <pad>. Broadcasts to
                    [batch_size, n_heads, trg_len, src_len] in Transformer,
                    or squeezes to [batch_size, src_len] in LSTM Attention.)
        trg_mask:  # [batch_size, 1, trg_len, trg_len]
                   (Combines padding mask and causal lower-triangular mask.)
    """
    # 1. Source padding mask: [batch_size, 1, 1, src_len]
    src_mask = (src != pad_idx).unsqueeze(1).unsqueeze(2)

    # 2. Target padding mask: [batch_size, 1, 1, trg_len]
    trg_pad_mask = (trg_input != pad_idx).unsqueeze(1).unsqueeze(2)

    # 3. Target causal look-ahead mask: [trg_len, trg_len]
    trg_len = trg_input.size(1)
    trg_sub_mask = torch.tril(
        torch.ones((trg_len, trg_len), device=src.device, dtype=torch.bool)
    )

    # Combine padding and causal mask: [batch_size, 1, trg_len, trg_len]
    trg_mask = trg_pad_mask & trg_sub_mask.unsqueeze(0).unsqueeze(0)

    return src_mask, trg_mask


class IWSLT15Dataset(Dataset):
    def __init__(
        self,
        src_lines: List[str],
        trg_lines: List[str],
        src_tokenizer: UnifiedTokenizer,
        trg_tokenizer: UnifiedTokenizer,
        max_seq_len: int = None,
    ):
        self.src_lines = src_lines
        self.trg_lines = trg_lines
        self.src_tokenizer = src_tokenizer
        self.trg_tokenizer = trg_tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.src_lines)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        src_text = self.src_lines[idx]
        trg_text = self.trg_lines[idx]

        src_ids = self.src_tokenizer.encode(src_text, add_special_tokens=True)
        trg_ids = self.trg_tokenizer.encode(trg_text, add_special_tokens=True)

        # Optional subword truncation (preserves <eos> at the end)
        if self.max_seq_len is not None:
            if len(src_ids) > self.max_seq_len:
                src_ids = src_ids[: self.max_seq_len - 1] + [self.src_tokenizer.cfg.eos_idx]
            if len(trg_ids) > self.max_seq_len:
                trg_ids = trg_ids[: self.max_seq_len - 1] + [self.trg_tokenizer.cfg.eos_idx]

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(trg_ids, dtype=torch.long),
            src_text,
            trg_text,
        )


class NMTBatchCollator:
    """
    Dynamically pads each batch to the longest sequence in that batch
    and pre-computes `src_mask` and `trg_mask`.
    """
    def __init__(self, pad_idx: int = 0):
        self.pad_idx = pad_idx

    def __call__(self, batch) -> Dict[str, object]:
        src_tensors, trg_tensors, src_texts, trg_texts = zip(*batch)

        # Dynamic batch padding: [batch_size, max_len_in_batch]
        src_padded = pad_sequence(src_tensors, batch_first=True, padding_value=self.pad_idx)
        trg_padded = pad_sequence(trg_tensors, batch_first=True, padding_value=self.pad_idx)

        # Teacher-forcing shift for Decoder:
        # trg_input: [<sos>, w1, w2, ...] -> # [batch_size, trg_len - 1]
        # trg_y:     [w1, w2, ..., <eos>] -> # [batch_size, trg_len - 1]
        trg_input = trg_padded[:, :-1]
        trg_y = trg_padded[:, 1:]

        src_mask, trg_mask = create_masks(src_padded, trg_input, pad_idx=self.pad_idx)

        return {
            "src": src_padded,          # [batch_size, src_len]
            "trg": trg_padded,          # [batch_size, trg_len] (full sequence for LSTM if needed)
            "trg_input": trg_input,     # [batch_size, trg_len - 1]
            "trg_y": trg_y,             # [batch_size, trg_len - 1]
            "src_mask": src_mask,       # [batch_size, 1, 1, src_len]
            "trg_mask": trg_mask,       # [batch_size, 1, trg_len - 1, trg_len - 1]
            "src_texts": list(src_texts),
            "trg_texts": list(trg_texts),
        }


def build_dataloaders(
    cfg: NMTConfig
) -> Tuple[DataLoader, DataLoader, DataLoader, UnifiedTokenizer, UnifiedTokenizer]:
    """
    End-to-end pipeline: downloads data, cleans splits, trains/loads tokenizers,
    and returns (train_loader, val_loader, test_loader, src_tokenizer, trg_tokenizer).
    """
    download_iwslt15(cfg)

    # 1. Clean parallel splits
    train_src, train_trg = prepare_parallel_corpus(
        cfg.raw_data_dir / "train.en",
        cfg.raw_data_dir / "train.vi",
        cfg.processed_data_dir / "train.clean.en",
        cfg.processed_data_dir / "train.clean.vi",
        is_train=True,
    )
    val_src, val_trg = prepare_parallel_corpus(
        cfg.raw_data_dir / "tst2012.en",
        cfg.raw_data_dir / "tst2012.vi",
        cfg.processed_data_dir / "tst2012.clean.en",
        cfg.processed_data_dir / "tst2012.clean.vi",
        is_train=False,
    )
    test_src, test_trg = prepare_parallel_corpus(
        cfg.raw_data_dir / "tst2013.en",
        cfg.raw_data_dir / "tst2013.vi",
        cfg.processed_data_dir / "tst2013.clean.en",
        cfg.processed_data_dir / "tst2013.clean.vi",
        is_train=False,
    )

    # 2. Train or load UnifiedTokenizers on training split only
    src_tokenizer = UnifiedTokenizer(cfg, lang="en")
    src_tokenizer.train_or_load(
        cfg.processed_data_dir / "train.clean.en", vocab_size=cfg.src_vocab_size
    )

    trg_tokenizer = UnifiedTokenizer(cfg, lang="vi")
    trg_tokenizer.train_or_load(
        cfg.processed_data_dir / "train.clean.vi", vocab_size=cfg.trg_vocab_size
    )

    # 3. Create PyTorch Datasets
    train_ds = IWSLT15Dataset(
        train_src, train_trg, src_tokenizer, trg_tokenizer, max_seq_len=cfg.max_seq_len
    )
    val_ds = IWSLT15Dataset(
        val_src, val_trg, src_tokenizer, trg_tokenizer, max_seq_len=None
    )
    test_ds = IWSLT15Dataset(
        test_src, test_trg, src_tokenizer, trg_tokenizer, max_seq_len=None
    )

    collator = NMTBatchCollator(pad_idx=cfg.pad_idx)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collator
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collator
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collator
    )

    return train_loader, val_loader, test_loader, src_tokenizer, trg_tokenizer


# =====================================================================
# 4. SANITY CHECK / VERIFICATION SCRIPT
# =====================================================================

if __name__ == "__main__":
    # Quick verification of all 3 tokenization strategies + batch shapes
    for tok_strategy in ["word", "bpe", "sentencepiece"]:
        print("\n" + "=" * 65)
        print(f"Testing Tokenization Strategy: {tok_strategy.upper()}")
        print("=" * 65)
        cfg = NMTConfig(tokenizer_type=tok_strategy, batch_size=4)
        train_loader, val_loader, test_loader, src_tok, trg_tok = build_dataloaders(cfg)

        batch = next(iter(train_loader))
        print(f"Batch 'src' shape:       {batch['src'].shape}")        # [4, src_len]
        print(f"Batch 'trg_input' shape: {batch['trg_input'].shape}")  # [4, trg_len - 1]
        print(f"Batch 'trg_y' shape:     {batch['trg_y'].shape}")      # [4, trg_len - 1]
        print(f"Batch 'src_mask' shape:  {batch['src_mask'].shape}")   # [4, 1, 1, src_len]
        print(f"Batch 'trg_mask' shape:  {batch['trg_mask'].shape}")   # [4, 1, trg_len-1, trg_len-1]

        sample_vi_ids = batch["trg"][0]
        print(f"Original Vi:   {batch['trg_texts'][0]}")
        print(f"Subword Tokens:{trg_tok.ids_to_tokens(sample_vi_ids[:10])} ...")
        print(f"Decoded Vi:    {trg_tok.decode(sample_vi_ids)}")