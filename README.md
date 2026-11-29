# English-to-Vietnamese Neural Machine Translation (IWSLT'15)

End-to-end PyTorch implementation and comparative study of **Seq2Seq BiLSTM with Attention** (Bahdanau & Luong), **Custom Transformer (from scratch)**, and **EnViT5** (zero-shot & fine-tuned) on the **IWSLT'15 English–Vietnamese** benchmark.

## Key Features
- **From-Scratch Architectures:** Custom BiLSTM + Bahdanau/Luong Attention (`models/seq2seq_lstm.py`) and Custom Transformer (`models/transformer.py`) without black-box wrappers, exposing explicit 2D & Multi-Head cross-attention weights.
- **100% Unified DRY Engine:** Single shared training loop with FP16 Mixed Precision (`torch.amp`), Noam warmup scheduler, Batched Greedy Search, Vectorized GPU Beam Search ($K=4$ with length penalty), and `sacrebleu` evaluator.
- **Tokenization Ablation:** Unified Rust-backed tokenizer pipeline (`dataset.py`) comparing **Word-level**, **BPE**, and **SentencePiece (Unigram)** with NFC Vietnamese Unicode normalization.

## Quantitative Results (`tst2013` Official Test Set)

> Bảng này được sinh tự động bằng `python update_readme_table.py` từ `outputs/metrics_*.json` — không sửa tay giữa 2 marker.

<!-- RESULTS_TABLE_START -->
| Model | Tokenizer | Params | Train time | Test Loss ↓ | Test PPL ↓ | BLEU (Greedy) ↑ | BLEU (Beam) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BiLSTM + Bahdanau (BPE) | BPE | 18.7M | 2h10m | 2.6929 | 14.77 | 25.51 | 26.40 |
| BiLSTM + Luong (BPE) | BPE | 18.7M | 2h52m | 2.5657 | 13.01 | 25.93 | 26.50 |
| Transformer (Word) | Word-level | -- | -- | 2.1603 | 8.67 | 27.65 | 28.43 |
| Transformer (BPE) | BPE | -- | -- | 2.2288 | 9.29 | 27.52 | 28.63 |
| Transformer (SentencePiece) | SentencePiece | -- | -- | 1.9120 | 6.77 | 27.44 | 28.30 |
| BiLSTM + Bahdanau (BPE, TF=0.5) | BPE | 18.7M | 7h01m | 2.9346 | 18.81 | 23.67 | 24.87 |
| Transformer (BPE, LS=0.0) | BPE | 17.8M | 1h43m | 2.2407 | 9.40 | 27.30 | 27.73 |
| EnViT5 (Zero-shot) | SentencePiece | 275.1M | -- | 1.4143 | 4.11 | 37.37 | 38.35 |
| EnViT5 (Fine-tuned) | SentencePiece | 275.1M | 57m01s | 1.0033 | 2.73 | 39.31 | **39.61** |

_Params = số tham số trainable. Train time = tổng thời gian huấn luyện (không gồm đánh giá test). `--` = không có dữ liệu (vd. EnViT5 zero-shot không train)._

**Ablation (BLEU beam trên tst2013):**

| Ablation | Cấu hình A | BLEU (Beam) A | Cấu hình B | BLEU (Beam) B | Δ (B − A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Attention | Bahdanau | 26.40 | Luong | 26.50 | +0.10 |
| Teacher forcing | 1.0 | 26.40 | 0.5 | 24.87 | -1.53 |
| Label smoothing | 0.1 | 28.63 | 0.0 | 27.73 | -0.90 |
| EnViT5 | Zero-shot | 38.35 | Fine-tuned | 39.61 | +1.26 |
<!-- RESULTS_TABLE_END -->

**Lưu ý khi đọc bảng ablation:**
- Bahdanau (TF=1.0) được train với `--lr 5e-4`, vì ở `lr = 1e-3` (mặc định) huấn luyện bị kẹt (val BLEU 0.00 sau 20 epoch, tái lập được với seed 42). Luong và Bahdanau TF=0.5 dùng `lr = 1e-3`, nên hai hàng *Attention* và *Teacher forcing* còn chịu ảnh hưởng của learning rate, chưa phải so sánh chặt chẽ.
- Hàng *Label smoothing* so sánh với `transformer_bpe` (LS=0.1) hiện là kết quả cũ train 15 epoch, trong khi LS=0.0 train 20 epoch. Chưa so sánh công bằng cho đến khi có bản 20 epoch.
- Mỗi cấu hình chỉ chạy một lần (seed 42), chênh lệch dưới 1 BLEU chưa chắc có ý nghĩa.

### Training Dynamics & BLEU Comparison
![Learning Curves](outputs/fig_learning_curves.png)
![BLEU Comparison](outputs/fig_bleu_comparison.png)

## Pretrained Checkpoints

Checkpoint tốt nhất (`*_best.pt`, chọn theo val BLEU) được lưu trên Google Drive:

**<https://drive.google.com/drive/folders/1cROXqshZCSNHCKj5AbY9vx85Fg63vS1B?usp=sharing>**

| Experiment (`--exp_tag`) | File | Trên Drive |
| :--- | :--- | :---: |
| `seq2seq_lstm_bahdanau_bpe` | `seq2seq_lstm_bahdanau_bpe_best.pt` | Có |
| `seq2seq_lstm_luong_bpe` | `seq2seq_lstm_luong_bpe_best.pt` | Có |
| `transformer_bpe_ls0` | `transformer_bpe_ls0_best.pt` | Có |
| `seq2seq_lstm_bahdanau_bpe_tf05` | `seq2seq_lstm_bahdanau_bpe_tf05_best.pt` | (kết quả vẫn có trong `outputs/`) |
| `transformer_word` / `transformer_bpe` / `transformer_sentencepiece` | `<exp_tag>_best.pt` | Chưa (do Thành viên 1 quản lý) |

EnViT5 là mô hình pretrained `VietAI/envit5-translation` tải trực tiếp từ HuggingFace; `finetune_pretrained.py` không lưu lại trọng số fine-tune (chỉ lưu metrics và `preds_*.json`).

Tải checkpoint về thư mục `checkpoints/` và đánh giá lại không cần train:
```bash
python -m pip install gdown
python -m gdown --folder "https://drive.google.com/drive/folders/1cROXqshZCSNHCKj5AbY9vx85Fg63vS1B" -O checkpoints
python train.py --model_type transformer --tokenizer_type bpe --eval_only --exp_tag transformer_bpe_ls0
```
Với BiLSTM nhớ truyền đúng `--attn_type` (và `--teacher_forcing_ratio` nếu dùng) khớp với lúc train.

## Reproducibility: chạy lại trên môi trường sạch

Yêu cầu: Python 3.10+, GPU CUDA (T4/P100 16GB đủ; CPU chạy được nhưng rất chậm), mạng để tải IWSLT'15 (qua `kagglehub`) và EnViT5.

```bash
git clone https://github.com/krisroze/envi_nmt.git && cd envi_nmt
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# (tùy chọn) wandb login

# Kiểm tra nhanh (smoke test, ~vài phút): engine + decoding + heatmap trên 16 câu
python engine.py

# Chạy toàn bộ thí nghiệm của BiLSTM / ablation / EnViT5, tự bỏ qua bước đã xong
bash run_member2.sh                 # thêm WANDB=1 để log lên Weights & Biases
python update_readme_table.py       # sinh lại bảng kết quả ở trên
python analyze_results.py           # sinh lại biểu đồ + bảng LaTeX
```

Ghi chú tái lập:
- Bahdanau (TF=1.0) cần `--lr 5e-4` (xem lưu ý dưới bảng ablation); các thí nghiệm khác dùng `lr` mặc định `1e-3`.
- Seed cố định `42` (`configs.py`, `train.py`). Beam search / BLEU có thể lệch ±0.1–0.3 giữa các GPU do khác biệt FP16.
- `train.py` tự lưu `outputs/preds_<exp_tag>.json` và `outputs/metrics_<exp_tag>.json` (gồm số tham số, tên GPU, thời gian train).
- Dữ liệu/checkpoint/log (`data/`, `checkpoints/`, `runs/`, `wandb/`) không commit lên Git.

### Thời gian chạy tham khảo
Xem cột *Train time* trong bảng kết quả (đo trên GPU ghi trong trường `hardware` của từng `metrics_*.json`).

## Quickstart (từng lệnh riêng lẻ)
```bash
# BiLSTM + Bahdanau / Luong (BPE, 20 epochs)
python train.py --model_type seq2seq_lstm --attn_type bahdanau --tokenizer_type bpe --epochs 20 --batch_size 128 --lr 5e-4
python train.py --model_type seq2seq_lstm --attn_type luong    --tokenizer_type bpe --epochs 20 --batch_size 128

# Ablation: teacher forcing 0.5 và label smoothing 0.0
python train.py --model_type seq2seq_lstm --attn_type bahdanau --tokenizer_type bpe --epochs 20 --batch_size 128 \
    --teacher_forcing_ratio 0.5 --exp_tag seq2seq_lstm_bahdanau_bpe_tf05
python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 \
    --label_smoothing 0.0 --exp_tag transformer_bpe_ls0

# Transformer from scratch (BPE)
python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128

# EnViT5: zero-shot vs fine-tuned
python finetune_pretrained.py --epochs 0
python finetune_pretrained.py --epochs 1 --max_train_samples 30000
```