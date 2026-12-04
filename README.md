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
| BiLSTM + Bahdanau (TF=0.5) | BPE | 18.7M | 7h01m | 2.9346 | 18.81 | 23.67 | 24.87 |
| Transformer (Word, 20ep) | Word-level | 16.5M | 2h12m | 2.1689 | 8.75 | 27.42 | 28.06 |
| Transformer (BPE, 20ep) | BPE | 17.8M | 3h29m | 2.2201 | 9.21 | 27.62 | 28.20 |
| Transformer (SentencePiece, 20ep) | SentencePiece | 17.8M | 2h47m | 1.9030 | 6.71 | 28.21 | 28.43 |
| Transformer (2 Layers) | BPE | 16.0M | 54m47s | 2.2782 | 9.76 | 27.82 | 27.95 |
| Transformer (4 Layers) | BPE | 19.7M | 1h21m | 2.2039 | 9.06 | 28.43 | 28.55 |
| Transformer (No PosEnc) | BPE | 17.8M | 1h08m | 2.9631 | 19.36 | 14.42 | 15.00 |
| Transformer (LS=0.0) | BPE | 17.8M | 1h43m | 2.2407 | 9.40 | 27.30 | 27.73 |
| EnViT5 (Zero-shot) | SentencePiece | 275.1M | -- | 1.4143 | 4.11 | 37.37 | 38.35 |
| EnViT5 (Fine-tuned) | SentencePiece | 275.1M | 57m01s | 1.0033 | 2.73 | 39.31 | **39.61** |

_Params = số tham số trainable. Train time = tổng thời gian huấn luyện (không gồm đánh giá test). `--` = không có dữ liệu (vd. EnViT5 zero-shot không train)._

**Ablation (BLEU beam trên tst2013):**

| Ablation | Cấu hình A | BLEU (Beam) A | Cấu hình B | BLEU (Beam) B | Δ (B − A) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Attention (BiLSTM) | Bahdanau | 26.40 | Luong | 26.50 | +0.10 |
| Teacher forcing (BiLSTM) | 1.0 | 26.40 | 0.5 | 24.87 | -1.53 |
| Label smoothing (Transformer) | 0.1 | 28.20 | 0.0 | 27.73 | -0.47 |
| Positional Encoding (Transformer) | With PosEnc | 28.20 | No PosEnc | 15.00 | -13.20 |
| Depth L=3 vs L=2 (Transformer) | L=3 | 28.20 | L=2 | 27.95 | -0.26 |
| Depth L=3 vs L=4 (Transformer) | L=3 | 28.20 | L=4 | 28.55 | +0.34 |
| EnViT5 Fine-tuning | Zero-shot | 38.35 | Fine-tuned | 39.61 | +1.26 |
<!-- RESULTS_TABLE_END -->

**Lưu ý khi đọc bảng ablation:**
- Bahdanau (TF=1.0) được train với `--lr 5e-4`, vì ở `lr = 1e-3` (mặc định) huấn luyện bị kẹt (val BLEU 0.00 sau 20 epoch, tái lập được với seed 42). Luong và Bahdanau TF=0.5 dùng `lr = 1e-3`.
- Ba cấu hình Transformer Tokenizer (`word_20ep`, `bpe_20ep`, `sentencepiece_20ep`) được chuẩn hóa cùng 20 epochs, batch size 128, seed 42; đồng thời đã chạy Beam Search sweep ($K \in \{1, 2, 4, 8\}$) trên `transformer_bpe` (`outputs/beam_sweep_transformer_bpe.json`: BLEU $27.62 \to 28.11 \to 28.20 \to 28.27$).
- Mỗi cấu hình chỉ chạy một lần (seed 42), chênh lệch dưới 1 BLEU chưa chắc có ý nghĩa thống kê.

### Training Dynamics, BLEU Comparison & Error Analysis
![Learning Curves](outputs/fig_learning_curves.png)
![BLEU Comparison](outputs/fig_bleu_comparison.png)
![Error Analysis by Source Length](outputs/fig_error_by_length.png)
![Length Ablation](outputs/fig_ablation_length_bleu.png)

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