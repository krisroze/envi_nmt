# English-to-Vietnamese Neural Machine Translation (IWSLT'15)

End-to-end PyTorch implementation and comparative study of **Seq2Seq BiLSTM with Attention** (Bahdanau & Luong), **Custom Transformer (from scratch)**, and **Fine-tuned EnViT5** on the **IWSLT'15 English–Vietnamese** benchmark.

## Key Features
- **From-Scratch Architectures:** Custom BiLSTM + Bahdanau/Luong Attention (`models/seq2seq_lstm.py`) and Custom Transformer (`models/transformer.py`) without black-box wrappers, exposing explicit 2D & Multi-Head cross-attention weights.
- **100% Unified DRY Engine:** Single shared training loop with FP16 Mixed Precision (`torch.amp`), Noam warmup scheduler, Batched Greedy Search, Vectorized GPU Beam Search ($K=4$ with length penalty), and `sacrebleu` evaluator.
- **Tokenization Ablation:** Unified Rust-backed tokenizer pipeline (`dataset.py`) comparing **Word-level**, **BPE**, and **SentencePiece (Unigram)** with NFC Vietnamese Unicode normalization.

## Quantitative Results (`tst2013` Official Test Set)

| Model Architecture | Tokenizer | Test Loss ↓ | Test PPL ↓ | BLEU (Greedy) ↑ | BLEU (Beam K=4) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BiLSTM + Bahdanau** (From Scratch) | BPE | 2.5563 | 12.89 | 25.91 | **26.71** |
| **Transformer** (From Scratch) | Word-level | 2.1603 | 8.67 | 27.65 | **28.43** |
| **Transformer** (From Scratch) | SentencePiece | **1.9120** | **6.77** | 27.44 | **28.30** |
| **Transformer** (From Scratch, L=3) | BPE | 2.2288 | 9.29 | 27.52 | **28.63** |
| **Transformer** (Ablation: L=2) | BPE | 2.2782 | 9.76 | 27.82 | **27.95** |
| **Transformer** (Ablation: L=4) | BPE | 2.2039 | 9.06 | 28.43 | **28.55** |
| **Transformer** (Ablation: No PosEnc) | BPE | 2.9631 | 19.36 | 14.42 | **15.00** |
| **Pretrained EnViT5** (Fine-Tuned Baseline) | SentencePiece | 1.0318 | -- | 39.63 | **39.70** |

### Training Dynamics, BLEU Comparison & Length Ablation
![Learning Curves](outputs/fig_learning_curves.png)
![BLEU Comparison](outputs/fig_bleu_comparison.png)
![Length Ablation](outputs/fig_ablation_length_bleu.png)

## Quickstart
```bash
pip install -r requirements.txt

# Train & evaluate Seq2Seq BiLSTM + Bahdanau Attention (BPE)
python train.py --model_type seq2seq_lstm --attn_type bahdanau --tokenizer_type bpe --epochs 15 --batch_size 128

# Train & evaluate Custom Transformer from scratch (BPE)
python train.py --model_type transformer --tokenizer_type bpe --epochs 15 --batch_size 128

# Run Pretrained EnViT5 Baseline & generate plots/LaTeX tables
python finetune_pretrained.py --epochs 1
python analyze_results.py
