# Tài liệu Ôn tập Vấn đáp Cá nhân (30% Điểm — Ngưỡng liệt < 4/10)

> **Cấu trúc chấm vấn đáp (5–7 phút/người):** Giảng viên hỏi về phần bạn phụ trách + ít nhất 1 câu về phần của bạn khác + có thể chỉ ngẫu nhiên 1 đoạn code trong repo.

---

## Phần 1: Hiểu phần code phụ trách (3/10 điểm)

### 1.1. Câu hỏi về Mask (`dataset.py` L346–383 & `models/transformer.py` L91–93)
- **Hỏi:** *Vì sao `src_mask` có shape `[B, 1, 1, src_len]` còn `trg_mask` có shape `[B, 1, trg_len, trg_len]`? Vì sao dùng `-1e4` thay vì `-float('inf')`?*
- **Trả lời:**
  - `src_mask` là padding mask (`src != pad_idx`), thêm 2 chiều `1, 1` để broadcast trực tiếp lên `[B, n_heads, len_q, src_len]` trong cả Encoder Self-Attention lẫn Decoder Cross-Attention.
  - `trg_mask` kết hợp `trg_pad_mask` AND với ma trận tam giác dưới `torch.tril` để ngăn token vị trí $t$ nhìn thấy token tương lai $t+1, \dots, T$ (causal mask).
  - Dùng `-1e4` thay vì `-1e9` hoặc `-inf` vì nhóm bật **FP16 Mixed Precision (`torch.amp`)**: giá trị nhỏ nhất của `float16` là `-65504`; `-1e9` gây overflow thành `-inf` và dễ sinh `NaN` khi một hàng bị mask toàn bộ hoặc khi tính gradient.

### 1.2. Câu hỏi về Transformer tự cài (`models/transformer.py`)
- **Hỏi:** *Hàm `MultiHeadAttention.forward` tách và gộp head như thế nào? Vì sao phải gọi `.contiguous()` trước `.view()`?*
- **Trả lời:** Sau phép chiếu tuyến tính $W_q, W_k, W_v$, tensor `[B, L, d_model]` được `.view(B, -1, n_heads, d_k).transpose(1, 2)` thành `[B, n_heads, L, d_k]` để tính `ScaledDotProductAttention` song song cho cả 8 head. Khi gộp lại, `.transpose(1, 2)` làm tensor không liên tục trong bộ nhớ (non-contiguous), nên bắt buộc gọi `.contiguous()` trước `.view(B, -1, d_model)`.
- **Hỏi:** *Khác biệt giữa Pre-LN (code nhóm dùng) và Post-LN (bài báo Vaswani 2017 gốc)?*
- **Trả lời:** Code nhóm áp dụng `LayerNorm` **trước** mỗi sublayer (`x = x + sublayer(norm(x))`) và có `encoder_norm` / `decoder_norm` ở cuối stack. Pre-LN giúp gradient truyền thẳng qua nhánh residual tốt hơn, ít nhạy cảm với warmup và hội tụ ổn định hơn trên 1 GPU.

### 1.3. Câu hỏi về BiLSTM-Attention (`models/seq2seq_lstm.py`) — *Cả 3 người đều phải nắm!*
- **Hỏi:** *Vì sao Encoder dùng `pack_padded_sequence`? Cầu nối `enc_out_bridge` / `init_h_bridge` dùng làm gì?*
- **Trả lời:** `pack_padded_sequence` giúp nhánh **Backward LSTM** không xử lý các token `<pad>` ở cuối câu (nếu không pack, trạng thái ẩn backward sẽ bị nhiễu bởi padding). Vì Encoder là 2 chiều (`2 * d_model`) còn Decoder là 1 chiều (`d_model`), cần các lớp tuyến tính `enc_out_bridge`, `init_h_bridge`, `init_c_bridge` để chiếu từ `2 * d_model → d_model`.
- **Hỏi:** *Khác biệt giữa Bahdanau và Luong Attention trong `AttentionLayer`?*
- **Trả lời:** Bahdanau (Additive) tính $v_a^\top \tanh(W_q s_t + W_k h_i)$ (tốn bộ nhớ 4D `[B, T, S, D]` hơn), còn Luong (General/Multiplicative) tính $s_t^\top W_a h_i$ bằng phép nhân ma trận `torch.bmm` nhanh hơn.

### 1.4. Câu hỏi về Beam Search & Engine (`decoding.py` & `engine.py`)
- **Hỏi:** *Hàm `_reorder_beam_state` làm gì? Vì sao không viết riêng cho LSTM và Transformer?*
- **Trả lời:** Sau mỗi bước chọn top-$K$ beam mới, các beam có thể đến từ cùng một parent beam. `_reorder_beam_state` sắp xếp lại trạng thái encoder/decoder tương ứng (`index_select` trên dim 0 cho Transformer memory `[K, S, D]`, và dim 0 cho `enc_out`, dim 1 cho `(h, c)` của LSTM `[L, K, D]`) giúp 1 hàm `beam_search_decode` dùng chung cho cả hai kiến trúc.
- **Hỏi:** *Vì sao `NMTTrainer` có 2 hàm loss `train_criterion` và `eval_criterion`?*
- **Trả lời:** Lúc train dùng `label_smoothing=0.1` để chống overconfidence, nhưng lúc eval dùng `label_smoothing=0.0` để `exp(val_loss)` đúng bằng công thức toán học của Perplexity (PPL).

---

## Phần 2: Hiểu phương pháp (3/10 điểm)

- **Tại sao Transformer không dùng RNN mà vẫn biết thứ tự từ?**  
  Nhờ cộng vector `PositionalEncoding` (hàm `sin`/`cos` đa tần số) vào token embedding. Nhóm đã chứng minh trực tiếp bằng thực nghiệm ablation `No PosEnc`: khi bỏ PE, Beam BLEU tụt từ **28.63 → 15.00** (-13.63 điểm) và câu >40 từ tụt xuống chỉ còn **10.87 BLEU**.
- **Vì sao trong Scaled Dot-Product Attention phải chia cho $\sqrt{d_k}$?**  
  Nếu các phần tử của $q, k$ có trung bình 0, phương sai 1 thì tích vô hướng $q \cdot k$ có phương sai bằng $d_k$. Khi $d_k$ lớn, giá trị logits lớn đẩy `softmax` vào vùng bão hòa (gradient tiến về 0). Chia $\sqrt{d_k}$ đưa phương sai về 1.
- **Tại sao Beam Search cần Length Penalty $\left(\frac{5 + L}{6}\right)^\alpha$?**  
  Vì log-xác suất luôn $\le 0$, tổng log-prob của câu dài luôn nhỏ hơn câu ngắn nên Beam Search thuần có xu hướng chọn câu dịch quá ngắn. Chia cho yếu tố độ dài ($\alpha=0.6$, Wu et al. 2016) cân bằng lại điểm số.
- **Tại sao dùng BPE / SentencePiece thay vì chỉ tách mức từ?**  
  Giảm mạnh tỉ lệ `<unk>` (OOV) trên từ hiếm, tên riêng và từ ghép, giữ kích thước softmax gọn (16k) mà vẫn bao phủ được từ vựng mở.

---

## Phần 3: Giải thích kết quả (2/10 điểm)

- **Vì sao Transformer (L=4) đạt 28.55 BLEU thấp hơn nhẹ L=3 (28.63) dù có nhiều tham số hơn?**  
  IWSLT'15 chỉ có 133k cặp câu. Với `L=4` (19.68M params), mô hình hội tụ nhanh hơn nhưng đạt đỉnh `val_bleu` sớm ở epoch 12 (`25.38`) rồi bắt đầu quá khớp nhẹ (`val_loss` tăng từ `2.382 → 2.401`), trong khi thời gian train tăng +48% so với `L=2`.
- **Vì sao câu mẫu *"my country was the best"* bị nhiều mô hình tự cài dịch thành *"người giỏi nhất"*?**  
  Do thiên lệch thống kê (contextual bias) trong corpus TED Talks tiếng Việt: cụm *"the best"* thường đi cùng chủ thể chỉ người (*người giỏi nhất*), trong khi EnViT5 nhờ tiền huấn luyện trên hàng chục triệu câu đã giữ đúng ngữ nghĩa *"tốt nhất"*.
- **Có thêm thời gian nhóm sẽ thử gì?**  
  (1) Chia sẻ trọng số Embedding–Output projection (*Weight Tying*) để giảm ~4M tham số và chống overfitting cho `L=4`; (2) Tăng cường dữ liệu bằng Back-Translation; (3) Đánh giá thêm bằng COMET thay vì chỉ $n$-gram BLEU.

---

## Phần 4: Xử lý tình huống tại chỗ (2/10 điểm)

- **Tình huống 1:** *Nếu tăng `dropout` từ `0.1` lên `0.3` cho `Transformer L=4` thì điều gì xảy ra?*  
  → `train_loss` sẽ giảm chậm hơn (cần nhiều epoch hơn, vd 25–30 epochs), nhưng khoảng cách `train_loss` và `val_loss` thu hẹp lại, giảm overfitting sau epoch 12 và có thể giúp `L=4` vượt `L=3`.
- **Tình huống 2:** *Nếu tắt `warmup_steps` (`warmup_steps = 1`) với Noam scheduler thì sao?*  
  → Learning rate khởi đầu quá lớn khi các trọng số Attention còn ngẫu nhiên dễ làm bùng nổ gradient / kẹt ở local minimum trong những bước đầu.
- **Tình huống 3 (Sửa code nhanh):** *Nếu giảng viên yêu cầu bật Weight Tying trong `models/transformer.py`?*  
  → Chỉ cần thêm 1 dòng sau `self.fc_out = nn.Linear(cfg.d_model, trg_vocab_size)` (trước hoặc sau `_init_weights`): `self.fc_out.weight = self.trg_embedding.weight`.
- **Tình huống 4 (Sửa code nhanh):** *Nếu giảng viên yêu cầu đổi `PositionwiseFeedForward` từ `ReLU` sang `GELU`?*  
  → Sửa `F.relu(self.fc1(x))` thành `F.gelu(self.fc1(x))` tại dòng 184 của `models/transformer.py`.
