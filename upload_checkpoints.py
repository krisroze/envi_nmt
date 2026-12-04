"""upload_checkpoints.py

Upload (hoặc tải về) các checkpoint tốt nhất `checkpoints/*_best.pt` lên HuggingFace Hub.

Upload:
    huggingface-cli login            # hoặc: export HF_TOKEN=hf_xxx
    python upload_checkpoints.py --repo_id <user>/envi-nmt-iwslt15

Download (máy sạch, để chạy lại --eval_only mà không cần train):
    python upload_checkpoints.py --repo_id <user>/envi-nmt-iwslt15 --download

Lưu ý: checkpoint giữ nguyên optimizer/scheduler state vì `train.py --eval_only`
gọi load_checkpoint() cần các khóa đó. EnViT5 fine-tune không lưu checkpoint trong
finetune_pretrained.py nên không có trong danh sách upload.
"""
import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from configs import NMTConfig


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def build_model_card(repo_id: str, out_dir: Path, ckpts) -> str:
    rows = []
    for ck in ckpts:
        tag = ck.name[: -len("_best.pt")]
        m = out_dir / f"metrics_{tag}.json"
        if m.exists():
            d = json.loads(m.read_text(encoding="utf-8"))
            rows.append(
                f"| `{ck.name}` | {d.get('num_params', 0) / 1e6:.1f}M "
                f"| {d['test_bleu_greedy']:.2f} | {d['test_bleu_beam']:.2f} |"
            )
        else:
            rows.append(f"| `{ck.name}` | -- | -- | -- |")
    table = "\n".join(rows)
    return f"""---
language:
- en
- vi
tags:
- machine-translation
- iwslt15
license: mit
---
# {repo_id}

Checkpoints tốt nhất (theo val BLEU) cho bài toán dịch máy Anh–Việt trên IWSLT'15.
Code & hướng dẫn chạy lại: xem README của repo GitHub của nhóm.

| File | Params | BLEU greedy (tst2013) | BLEU beam (tst2013) |
| :--- | :---: | :---: | :---: |
{table}

## Cách dùng
```bash
python upload_checkpoints.py --repo_id {repo_id} --download
python train.py --model_type transformer --tokenizer_type bpe --eval_only --exp_tag transformer_bpe
```
Tên file phải khớp `<exp_tag>_best.pt` để `train.py --eval_only` tìm thấy.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", required=True, help="vd: username/envi-nmt-iwslt15")
    ap.add_argument("--download", action="store_true", help="Tải checkpoint về thay vì upload")
    ap.add_argument("--private", action="store_true", help="Tạo repo private (khuyến nghị nếu repo GitHub đang private)")
    ap.add_argument("--include_last", action="store_true", help="Upload cả *_last.pt (nặng, thường không cần)")
    ap.add_argument("--dry_run", action="store_true", help="Chỉ liệt kê file sẽ upload")
    args = ap.parse_args()

    cfg = NMTConfig()
    ckpt_dir = cfg.checkpoint_dir
    out_dir = cfg.root_dir / "outputs"

    if args.download:
        path = snapshot_download(
            repo_id=args.repo_id,
            local_dir=str(ckpt_dir),
            allow_patterns=["*.pt"],
        )
        print(f"[Download] Đã tải checkpoint về {path}")
        for p in sorted(ckpt_dir.glob("*.pt")):
            print(f"  - {p.name} ({human(p.stat().st_size)})")
        return

    pattern = "*.pt" if args.include_last else "*_best.pt"
    ckpts = sorted(ckpt_dir.glob(pattern))
    if not ckpts:
        sys.exit(f"Không thấy file {pattern} trong {ckpt_dir}. Hãy train trước.")

    print(f"Sẽ upload {len(ckpts)} file lên {args.repo_id}:")
    for p in ckpts:
        print(f"  - {p.name} ({human(p.stat().st_size)})")
    if args.dry_run:
        return

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    for p in ckpts:
        print(f"[Upload] {p.name} ...")
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=p.name,
            repo_id=args.repo_id,
            repo_type="model",
        )

    card = build_model_card(args.repo_id, out_dir, [c for c in ckpts if c.name.endswith("_best.pt")])
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo_id,
        repo_type="model",
    )
    print(f"[Done] https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()