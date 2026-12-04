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
