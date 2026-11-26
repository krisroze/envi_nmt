# Hướng dẫn Cải tiến, Huấn luyện & Phối hợp Nhóm (Đề tài 8: Dịch máy Anh–Việt)

Tài liệu này hướng dẫn quy trình làm việc trên GitHub, bật log huấn luyện (Weights & Biases / TensorBoard), và chi tiết các đầu việc cải tiến + lệnh chạy thí nghiệm cho từng thành viên nhằm đáp ứng trọn vẹn **Rubric chấm điểm** và **Quy định chung** của môn Học sâu.

---

## 1. Quy trình GitHub & Tuân thủ Quy định môn học (Bắt buộc)

### 1.1. Thiết lập Repo & Quyền truy cập (Chủ repo làm ngay)
1. **Chuyển repo sang chế độ Private** trên GitHub (`Settings -> Danger Zone -> Change repository visibility -> Private`) để tránh bị nhóm khác sao chép gây trùng lặp khi quét MOSS/JPlag.
2. **Mời giảng viên và 2 thành viên còn lại** vào repo (`Settings -> Collaborators -> Add people`).
3. **Chia sẻ log huấn luyện:**
   - **Cách khuyến nghị (Weights & Biases):** Tạo 1 project chung (vd: `envi-nmt-iwslt15`), mời cả 3 thành viên và bật chia sẻ link dashboard cho giảng viên.
   - **Cách thay thế (TensorBoard):** TensorBoard đã được bật mặc định (`runs/<exp_tag>`), có thể xem tại máy bằng `tensorboard --logdir runs` hoặc nén/upload log lên TensorBoard.dev / Drive khi báo cáo tiến độ.

### 1.2. Quy tắc Git Branch & Commit cho cả 3 thành viên
Để đảm bảo điểm **Quá trình (10%)** và chứng minh đóng góp cá nhân rõ ràng:
- **Tuyệt đối không** đẩy toàn bộ code vào 1 commit duy nhất. Mỗi thành viên dùng **tài khoản GitHub cá nhân**, duy trì **tối thiểu 2–3 commit có ý nghĩa mỗi tuần**.
- Làm việc trên nhánh riêng rồi mở Pull Request (PR) vào `main`:

```bash
# Cài đặt môi trường (chạy lần đầu)
git clone https://github.com/krisroze/envi_nmt.git
cd envi_nmt
pip install -r requirements.txt

# Đăng nhập Weights & Biases (nếu dùng W&B)
wandb login

# Tạo nhánh riêng theo thành viên
# Thành viên 1:
git checkout -b feat/tv1-eval-error-analysis
# Thành viên 2:
git checkout -b feat/tv2-lstm-envit5-logging
# Thành viên 3:
git checkout -b feat/tv3-transformer-ablation-demo
```

- **Không bao giờ commit** thư mục `data/`, `checkpoints/`, `runs/`, `wandb/` hay file `*.pt` (`.gitignore` đã chặn sẵn). Chỉ commit code (`.py`), báo cáo (`.tex`), biểu đồ (`outputs/*.png`), và file kết quả (`outputs/metrics_*.json`, `outputs/preds_*.json`).

---

## 2. Các nâng cấp đã có sẵn trong Codebase

Codebase đã được cập nhật các tính năng sau để sẵn sàng cho toàn bộ thí nghiệm:
- **Logging tự động:** [engine.py](engine.py) và [finetune_pretrained.py](finetune_pretrained.py) đã tích hợp **TensorBoard** (mặc định bật) và **Weights & Biases** (thêm cờ `--use_wandb --wandb_project envi-nmt-iwslt15`).
- **Sửa lỗi ghi đè checkpoint:** Checkpoint của LSTM đã phân biệt rõ `seq2seq_lstm_bahdanau_bpe_best.pt` và `seq2seq_lstm_luong_bpe_best.pt`.
- **Lưu toàn bộ bản dịch tập test (`tst2013`):** Mỗi lần chạy `train.py` hoặc `finetune_pretrained.py` sẽ tự động lưu `outputs/preds_<exp_tag>.json` (chứa `src`, `ref`, `greedy_pred`, `beam_pred`) phục vụ phân tích lỗi mà không cần decode lại.
- **Sửa lỗi `test_loss` của EnViT5:** [finetune_pretrained.py](finetune_pretrained.py) hiện tính đúng `test_loss` và `test_ppl` trên `tst2013`, đồng thời hỗ trợ mốc Zero-shot (`--epochs 0`).
- **Hỗ trợ cờ Ablation qua CLI:** `--teacher_forcing_ratio`, `--label_smoothing`, `--dropout`, `--no_pos_enc`, `--exp_tag`.

---

## 3. Hướng dẫn chi tiết cho Thành viên 1 (Dữ liệu, Tokenizer, Decoding & Error Analysis)

### Nhiệm vụ cải tiến code
1. **Thống kê dữ liệu (EDA):** Viết script `eda_iwslt15.py` in ra bảng thống kê cho `train`, `tst2012`, `tst2013`: số cặp câu trước/sau lọc, độ dài trung bình/tối đa, số từ duy nhất, và **tỉ lệ token `<unk>` (OOV)** trên `tst2013` của 3 tokenizer (`word`, `bpe`, `sentencepiece`).
2. **Phân tích lỗi định lượng (`error_analysis.py`):** Đọc các file `outputs/preds_*.json` để:
   - Tính **BLEU và chrF++** phân theo 4 nhóm độ dài câu nguồn (`<15`, `15–25`, `25–40`, `>40` từ) và vẽ biểu đồ đường so sánh BiLSTM vs Transformer vs EnViT5.
   - Trích xuất tự động 10 câu có điểm sentence-BLEU cao nhất và thấp nhất giữa BiLSTM và Transformer để phân loại lỗi (bỏ sót vế câu, lặp từ, dịch sai ngữ cảnh như *"the best" → "người giỏi nhất"*, lỗi từ hiếm/tên riêng).
3. **Khảo sát Beam Search:** Viết script hoặc vòng lặp đánh giá checkpoint tốt nhất (`--eval_only`) với `beam_size ∈ {1, 2, 4, 8}` để lập bảng đánh đổi giữa BLEU và thời gian suy luận (`beam_time_sec`).

### Lệnh train & đánh giá cần chạy (chuẩn hóa cùng 20 epochs)
> Thêm `--use_wandb` vào cuối mỗi lệnh nếu nhóm dùng Weights & Biases.

```bash
# 1. Chuẩn hóa 3 bộ Tokenizer trên Transformer (cùng 20 epochs để so sánh công bằng)
python train.py --model_type transformer --tokenizer_type word --epochs 20 --batch_size 128 --use_wandb
python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 --use_wandb
python train.py --model_type transformer --tokenizer_type sentencepiece --epochs 20 --batch_size 128 --use_wandb

# 2. Khảo sát Beam Size (chạy eval_only trên checkpoint tốt nhất, không cần train lại)
python train.py --model_type transformer --tokenizer_type bpe --beam_size 2 --eval_only --exp_tag transformer_bpe
python train.py --model_type transformer --tokenizer_type bpe --beam_size 8 --eval_only --exp_tag transformer_bpe

# 3. Sinh lại biểu đồ & bảng LaTeX tổng hợp
python analyze_results.py
```

### Phần báo cáo ACL & Trọng tâm vấn đáp
- **Báo cáo ACL:** Viết mục *Data & Preprocessing*, *Evaluation Metrics*, *Analysis (Ablation Tokenizer/Decoding & Error Analysis)*, và *Limitations*.
- **Ôn tập vấn đáp:** Chuẩn hóa Unicode NFC tiếng Việt trong [dataset.py](dataset.py), cơ chế BPE vs Unigram (SentencePiece), công thức `sacrebleu` & Perplexity, thuật toán `beam_search_decode` và Wu et al. (2016) length penalty `((5 + L) / 6)^alpha` trong [decoding.py](decoding.py).

---

## 4. Hướng dẫn chi tiết cho Thành viên 2 (Seq2Seq BiLSTM-Attention, Pretrained EnViT5 & Reproducibility)

### Nhiệm vụ cải tiến code
1. **Hoàn thiện thực nghiệm Seq2Seq BiLSTM:** Chạy đầy đủ cả **Bahdanau** và **Luong** attention cùng 20 epochs, kèm ablation `teacher_forcing_ratio` (`1.0` vs `0.5`) và `label_smoothing` (`0.0` vs `0.1`).
2. **Hoàn thiện mốc tham chiếu EnViT5:** Chạy cả **Zero-shot (`--epochs 0`)** và **Fine-tuned (`--epochs 1` hoặc `2`)** để chứng minh tác động của fine-tuning trên domain TED Talks (IWSLT'15).
3. **Quản lý Reproducibility & Trọng số:**
   - Upload các file checkpoint tốt nhất (`checkpoints/*_best.pt`) lên Google Drive hoặc HuggingFace Hub.
   - Cập nhật [README.md](README.md) bổ sung link tải checkpoint, bảng kết quả mới nhất (có thêm cột số tham số & thời gian train), và hướng dẫn chạy lại trên môi trường sạch.

### Lệnh train & đánh giá cần chạy
> Thêm `--use_wandb` vào cuối mỗi lệnh nếu nhóm dùng Weights & Biases.

```bash
# 1. Seq2Seq BiLSTM + Bahdanau Attention (BPE, 20 epochs)
python train.py --model_type seq2seq_lstm --attn_type bahdanau --tokenizer_type bpe --epochs 20 --batch_size 128 --use_wandb

# 2. Seq2Seq BiLSTM + Luong Attention (BPE, 20 epochs)
python train.py --model_type seq2seq_lstm --attn_type luong --tokenizer_type bpe --epochs 20 --batch_size 128 --use_wandb

# 3. Ablation Teacher Forcing (Scheduled Sampling = 0.5 trên BiLSTM-Bahdanau)
python train.py --model_type seq2seq_lstm --attn_type bahdanau --tokenizer_type bpe --epochs 20 --batch_size 128 --teacher_forcing_ratio 0.5 --exp_tag seq2seq_lstm_bahdanau_bpe_tf05 --use_wandb

# 4. Ablation Label Smoothing = 0.0 (so với mặc định 0.1)
python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 --label_smoothing 0.0 --exp_tag transformer_bpe_ls0 --use_wandb

# 5. Pretrained EnViT5: Zero-shot vs Fine-tuned (đã sửa đúng test_loss & test_ppl)
python finetune_pretrained.py --epochs 0 --use_wandb
python finetune_pretrained.py --epochs 1 --max_train_samples 30000 --use_wandb
```

### Phần báo cáo ACL & Trọng tâm vấn đáp
- **Báo cáo ACL:** Viết mục *Related Work*, *Method (Seq2Seq BiLSTM Bahdanau/Luong & Pretrained EnViT5)*, và *Experiments (thiết lập huấn luyện, phần cứng GPU, thời gian chạy)*.
- **Ôn tập vấn đáp:** Vì sao dùng `pack_padded_sequence` cho BiLSTM Encoder, cách nối forward/backward state (`enc_out_bridge`, `init_h_bridge`), công thức Additive (Bahdanau) vs Multiplicative (Luong) trong [models/seq2seq_lstm.py](models/seq2seq_lstm.py), vì sao mask dùng `-1e4` thay vì `-inf` khi bật FP16 AMP, cơ chế fine-tuning EnViT5.

---

## 5. Phần việc của Thành viên 3 (Chủ repo — Transformer Ablation, Trực quan hóa, Demo & LaTeX ACL)

Để 2 thành viên còn lại nắm rõ điểm giao nhau khi phối hợp:
1. **Ablation kiến trúc Transformer:**
   ```bash
   # Bỏ Positional Encoding (chứng minh vai trò thông tin vị trí)
   python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 --no_pos_enc --use_wandb

   # So sánh số tầng Encoder/Decoder (2 vs 3 vs 4 layers)
   python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 --num_layers 2 --exp_tag transformer_bpe_L2 --use_wandb
   python train.py --model_type transformer --tokenizer_type bpe --epochs 20 --batch_size 128 --num_layers 4 --exp_tag transformer_bpe_L4 --use_wandb
   ```
2. **Trực quan hóa Attention nâng cao:** Sinh heatmap cho 3–4 câu đa dạng (câu đảo ngữ tính từ–danh từ Anh–Việt, câu dài) để đối chiếu BiLSTM-Attention vs Transformer + giải thích 8-Head Grid.
3. **Demo tương tác (`app.py`):** Dựng app Gradio/Streamlit nạp checkpoint từ `checkpoints/` cho phép nhập câu tiếng Anh, chọn mô hình + Greedy/Beam, hiển thị câu dịch và vẽ Attention Heatmap trực tiếp khi thuyết trình.
4. **Khung báo cáo LaTeX ACL & Slide:** Quản lý template ACL (`\usepackage[final]{acl}`, tiếng Việt XeLaTeX/LuaLaTeX, BibTeX), vẽ sơ đồ kiến trúc, viết *Abstract*, *Introduction*, *Method (Transformer)*, *Conclusion*, *Đóng góp thành viên* (kèm mục khai báo công cụ AI), và ghép slide 10–12 phút.

---

## 6. Checklist Kiểm soát Tiến độ & Chuẩn bị Vấn đáp

- [ ] Repo đã chuyển **Private** và mời giảng viên + đủ 3 thành viên.
- [ ] Cả 3 thành viên đều có lịch sử commit đều đặn và PR trên GitHub.
- [ ] Link log huấn luyện **W&B / TensorBoard** đã chia sẻ với giảng viên.
- [ ] Đủ 3 mốc báo cáo đúng format ACL: Proposal (≤ 2 trang), Milestone (≤ 4 trang), Final `NhomXX_DeTai08.pdf` (≤ 8 trang nội dung + *Limitations* + *Đóng góp thành viên* + *Khai báo AI* + *References*).
- [ ] **Tập vấn đáp chéo (bắt buộc trước ngày bảo vệ):** Cả 3 thành viên dành 60 phút tự giải thích chéo các đoạn code cốt lõi của nhau (`create_masks`, `pack_padded_sequence`, `ScaledDotProductAttention`, `NoamScheduler`, `beam_search_decode`) để đảm bảo không ai dưới ngưỡng 4/10.
