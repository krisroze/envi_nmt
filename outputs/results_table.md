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
